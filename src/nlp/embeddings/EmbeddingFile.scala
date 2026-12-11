package nlp.embeddings

import crf.tensor.Backend
import nlp.util.Progress
import java.io.*
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.collection.mutable

/** Record-based files can load a corpus subset and preserve unrelated rows during saving. */
object EmbeddingFile {
  private val Magic = 0x454d4233
  private final case class Header(dimension: Int, subwords: Embedding.SubwordSettings)
  private final case class Row(kind: Int, name: String, frequency: Double, values: Array[Double])

  private def input(path: Path): DataInputStream =
    new DataInputStream(new BufferedInputStream(Files.newInputStream(path), 1024 * 1024))
  private def output(path: Path): DataOutputStream =
    new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(path), 1024 * 1024))

  private def readHeader(in: DataInputStream): Header = {
    require(in.readInt() == Magic,
      "Unsupported embedding format: expected EMB3")
    val dimension = in.readInt()
    require(dimension > 0, "Invalid embedding dimension")
    Header(dimension, Embedding.SubwordSettings(in.readInt(), in.readInt(), in.readInt(), in.readInt(), in.readBoolean()))
  }
  private def writeHeader(out: DataOutputStream, h: Header): Unit = {
    out.writeInt(Magic)
    out.writeInt(h.dimension)
    out.writeInt(h.subwords.prefixMin); out.writeInt(h.subwords.prefixMax)
    out.writeInt(h.subwords.ngramMin); out.writeInt(h.subwords.ngramMax)
    out.writeBoolean(h.subwords.enabled)
  }
  private def readValues(in: DataInputStream, dimension: Int): Array[Double] = {
    val values = new Array[Double](dimension * 2 + 2)
    for (i <- values.indices) values(i) = in.readDouble()
    values
  }
  private def writeRow(out: DataOutputStream, row: Row): Unit = {
    out.writeByte(row.kind); out.writeUTF(row.name); out.writeDouble(row.frequency)
    for (value <- row.values) out.writeDouble(value)
  }
  private def writePair(out: DataOutputStream, pair: (String, String), count: Double): Unit = {
    out.writeByte(3); out.writeUTF(pair._1); out.writeUTF(pair._2); out.writeDouble(count)
  }

  private def ensureRecordFormat(path: Path, progress: Progress): Unit = {
    if (!Files.exists(path)) return
    val prefix = input(path)
    val magic = try prefix.readInt() finally prefix.close()
    if (magic == Magic) return
    require(magic == 0xaced0005, "Unsupported embedding format: expected EMB3 or legacy Java snapshot")
    progress.message("[Embedding load] Converting legacy snapshot to EMB3")
    val legacy = new ObjectInputStream(new BufferedInputStream(Files.newInputStream(path), 1024 * 1024))
    val snapshot = try legacy.readObject() match {
      case saved: Embedding.PackedSnapshot => saved
      case _ => throw new IllegalArgumentException("Unsupported legacy embedding snapshot")
    } finally legacy.close()
    require(snapshot.version == 2 && snapshot.dimension > 0 && snapshot.tensors.size == 4,
      "Invalid legacy embedding snapshot")
    val size = snapshot.words.size + snapshot.subwords.size
    val width = snapshot.dimension
    require(snapshot.tensors(0).length == size * width && snapshot.tensors(1).length == size * width &&
      snapshot.tensors(2).length == size && snapshot.tensors(3).length == size &&
      snapshot.frequencies.length == snapshot.words.size &&
      snapshot.left.length == snapshot.right.length && snapshot.left.length == snapshot.counts.length,
      "Invalid legacy embedding arrays")
    val target = path.toAbsolutePath
    val temporary = Files.createTempFile(target.getParent, ".embedding-migration-", ".tmp")
    try {
      val out = output(temporary)
      try {
        writeHeader(out, Header(width, snapshot.settings))
        for (index <- 0 until size) {
          val word = index < snapshot.words.size
          val name = if (word) snapshot.words(index) else snapshot.subwords(index - snapshot.words.size)
          val values = new Array[Double](width * 2 + 2)
          System.arraycopy(snapshot.tensors(0), index * width, values, 0, width)
          System.arraycopy(snapshot.tensors(1), index * width, values, width, width)
          values(width * 2) = snapshot.tensors(2)(index)
          values(width * 2 + 1) = snapshot.tensors(3)(index)
          writeRow(out, Row(if (word) 1 else 2, name,
            if (word) snapshot.frequencies(index) else 0.0, values))
        }
        for (index <- snapshot.counts.indices) {
          val left = snapshot.left(index); val right = snapshot.right(index)
          require(left >= 0 && left < snapshot.words.size && right >= 0 && right < snapshot.words.size,
            "Invalid legacy co-occurrence index")
          writePair(out, (snapshot.words(left), snapshot.words(right)), snapshot.counts(index))
        }
        out.writeByte(0)
      } finally out.close()
      Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
      progress.message("[Embedding load] Legacy snapshot converted to EMB3")
    } finally Files.deleteIfExists(temporary)
  }

  def loadAll(file: String, progress: Progress): Embedding = {
    ensureRecordFormat(Path.of(file), progress)
    val in = input(Path.of(file))
    val header = try readHeader(in) finally in.close()
    readSelected(file, Set.empty, Set.empty, header.dimension, header.subwords, progress, true)
  }

  /** Only selected word/subword vectors and selected pair counts are retained in memory. */
  def loadSelected(file: String, selectedWords: Set[String], selectedPairs: Set[(String, String)],
                   dimension: Int, settings: Embedding.SubwordSettings, progress: Progress): Embedding =
    readSelected(file, selectedWords, selectedPairs, dimension, settings, progress, false)

  private def readSelected(file: String, selectedWords: Set[String], selectedPairs: Set[(String, String)],
                           dimension: Int, settings: Embedding.SubwordSettings, progress: Progress,
                           all: Boolean): Embedding = {
    if (!Files.exists(Path.of(file))) return Embedding.empty(dimension, settings)
    ensureRecordFormat(Path.of(file), progress)
    val neededSubwords = mutable.HashSet.empty[String]
    for (word <- selectedWords; subword <- settings.extract(word)) neededSubwords.add(subword)
    val wordRows = mutable.Map.empty[String, Row]
    val subwordRows = mutable.Map.empty[String, Row]
    val pairs = mutable.Map.empty[(String, String), Double]
    val frequencies = mutable.Map.empty[String, Double]
    val in = input(Path.of(file))
    progress.message("[Embedding load] Scanning file; retaining only selected corpus entries")
    try {
      val header = readHeader(in)
      require(header == Header(dimension, settings), "Embedding dimension/subword settings mismatch")
      var kind = in.readUnsignedByte()
      while (kind != 0) {
        if (kind == 1 || kind == 2) {
          val name = in.readUTF(); val frequency = in.readDouble()
          val wanted = all || (if (kind == 1) selectedWords.contains(name) else neededSubwords.contains(name))
          if (wanted) {
            val row = Row(kind, name, frequency, readValues(in, dimension))
            if (kind == 1) { wordRows.update(name, row); frequencies.update(name, frequency) }
            else subwordRows.update(name, row)
          } else in.skipNBytes((dimension.toLong * 2 + 2) * 8)
        } else {
          require(kind == 3, "Invalid embedding record")
          val pair = (in.readUTF(), in.readUTF()); val count = in.readDouble()
          if (all || selectedPairs.contains(pair)) pairs.update(pair, count)
        }
        kind = in.readUnsignedByte()
      }
    } finally in.close()
    // Adopt the selected maps directly; no second full copy during dictionary initialization.
    for (word <- selectedWords) frequencies.getOrElseUpdate(word, 0.0)
    val names = (frequencies.keysIterator ++ pairs.keysIterator.flatMap(pair => Iterator(pair._1, pair._2)))
      .map(Embedding.normalize).toSet.toVector.sorted
    val subwords = names.iterator.flatMap(settings.extract).toSet.toVector.sorted
    val size = names.size + subwords.size
    // Allocate the final resident tables once. Saved rows and new rows are staged only on CPU.
    val embedding = new Embedding(dimension, settings, names, subwords,
      Vector(Backend.zeros(Seq(size, dimension)), Backend.zeros(Seq(size, dimension)),
        Backend.zeros(Seq(size, 1)), Backend.zeros(Seq(size, 1))), pairs, frequencies)
    restoreRows(embedding, wordRows, subwordRows)
    progress.message(s"[Embedding load] Selected ${embedding.words.size} words, ${embedding.subwords.size} subwords, ${pairs.size} pairs")
    embedding
  }

  private def restoreRows(embedding: Embedding, words: mutable.Map[String, Row],
                          subwords: mutable.Map[String, Row]): Unit = {
    val names = embedding.words ++ embedding.subwords
    val tables = embedding.tables
    for (tableIndex <- tables.indices) {
      val table = tables(tableIndex)
      val width = table.shape(1)
      val offset = if (tableIndex < 2) tableIndex * embedding.dimension
        else embedding.dimension * 2 + tableIndex - 2
      var start = 0
      while (start < names.size) {
        val end = math.min(start + 1024, names.size)
        val values = new Array[Double]((end - start) * width)
        for (rowIndex <- start until end) {
          val row = if (rowIndex < embedding.words.size) words.get(names(rowIndex)) else subwords.get(names(rowIndex))
          if (row.nonEmpty)
            System.arraycopy(row.get.values, offset, values, (rowIndex - start) * width, width)
          else if (tableIndex < 2) {
            val random = new scala.util.Random(13L + tableIndex.toLong * names.size + rowIndex)
            var column = 0
            while (column < width) {
              values((rowIndex - start) * width + column) = (random.nextDouble() - .5) / math.sqrt(embedding.dimension)
              column += 1
            }
          }
        }
        val scope = new org.bytedeco.javacpp.PointerScope()
        try {
          val restored = Backend.tensorDouble(scala.collection.immutable.ArraySeq.unsafeWrapArray(values), Seq(end - start, width))
          Backend.copyRows(table, start, restored, 0, end - start)
        } finally scope.close()
        start = end
      }
    }
  }

  /** Snapshot at most 1024 rows at once, rather than transferring whole tables to Java heap. */
  private final class Rows(embedding: Embedding) {
    private var start = -1
    private var end = -1
    private var chunks = Vector.empty[Array[Double]]
    def row(index: Int, kind: Int, name: String): Row = {
      val tables = embedding.tables
      if (index < start || index >= end) {
        start = index
        end = math.min(index + 1024, tables.head.shape.head)
        val builder = Vector.newBuilder[Array[Double]]
        for (table <- tables) builder += Backend.toDoubleSeq(Backend.slice(table, 0, start, end)).toArray
        chunks = builder.result()
      }
      val values = new Array[Double](embedding.dimension * 2 + 2)
      var offset = 0
      for (i <- tables.indices) {
        val width = tables(i).shape(1)
        System.arraycopy(chunks(i), (index - start) * width, values, offset, width)
        offset += width
      }
      Row(kind, name, if (kind == 1) embedding.frequency(name) else 0.0, values)
    }
  }

  /** Merge selected updates while streaming untouched records verbatim in value. */
  def saveUpdated(file: String, embedding: Embedding, progress: Progress): Unit = {
    val path = Path.of(file).toAbsolutePath
    ensureRecordFormat(path, progress)
    Files.createDirectories(path.getParent)
    val temporary = Files.createTempFile(path.getParent, ".embedding-subset-", ".tmp")
    val words = mutable.Map.empty[String, Int]
    val subwords = mutable.Map.empty[String, Int]
    for (i <- embedding.words.indices) words.update(embedding.words(i), i)
    for (i <- embedding.subwords.indices) subwords.update(embedding.subwords(i), embedding.words.size + i)
    val writtenPairs = mutable.HashSet.empty[(String, String)]
    val rows = new Rows(embedding)
    val out = output(temporary)
    progress.message("[Embedding save] Updating selected entries; streaming unrelated entries")
    try {
      val header = Header(embedding.dimension, embedding.subwordSettings)
      writeHeader(out, header)
      if (Files.exists(path)) {
        val in = input(path)
        try {
          require(readHeader(in) == header, "Embedding file settings mismatch")
          var kind = in.readUnsignedByte()
          while (kind != 0) {
            if (kind == 1 || kind == 2) {
              val name = in.readUTF(); val frequency = in.readDouble()
              val existing = Row(kind, name, frequency, readValues(in, header.dimension))
              val replacement = if (kind == 1) words.remove(name) else subwords.remove(name)
              if (replacement.nonEmpty) writeRow(out, rows.row(replacement.get, kind, name))
              else writeRow(out, existing)
            } else {
              require(kind == 3, "Invalid embedding record")
              val pair = (in.readUTF(), in.readUTF()); val count = in.readDouble()
              val updated = embedding.counts.get(pair)
              writePair(out, pair, updated.getOrElse(count))
              if (updated.nonEmpty) writtenPairs.add(pair)
            }
            kind = in.readUnsignedByte()
          }
        } finally in.close()
      }
      for (index <- embedding.words.indices) {
        val name = embedding.words(index)
        if (words.contains(name)) writeRow(out, rows.row(index, 1, name))
      }
      for (index <- embedding.subwords.indices) {
        val name = embedding.subwords(index)
        if (subwords.contains(name)) writeRow(out, rows.row(embedding.words.size + index, 2, name))
      }
      for ((pair, count) <- embedding.counts)
        if (!writtenPairs.contains(pair)) writePair(out, pair, count)
      out.writeByte(0)
      out.close()
      Files.move(temporary, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
      progress.message("[Embedding save] Selected updates saved")
    } finally { out.close(); Files.deleteIfExists(temporary) }
  }

}
