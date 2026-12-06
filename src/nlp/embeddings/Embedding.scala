package nlp.embeddings

import crf.distributed.*
import crf.tensor.{Backend, StorchGpuTensor, StorchParameterTensor, Tensor}
import java.io.*
import java.nio.file.{Files, Path, StandardCopyOption}
import java.util.Locale
import scala.collection.mutable
import scala.collection.parallel.CollectionConverters.*
import scala.io.Source
import scala.util.{Random, Using}

final class Embedding private (
    val dimension: Int,
    val subwordSettings: Embedding.SubwordSettings,
    private var wordNames: Vector[String],
    private var subwordNames: Vector[String],
    private var tensors: Vector[Tensor],
    private val counts: mutable.Map[(String, String), Double],
    private val occurrences: mutable.Map[String, Double]
) {
  import Embedding.*

  def words: Vector[String] = wordNames
  def subwords: Vector[String] = subwordNames
  def tables: Vector[StorchGpuTensor] = tensors.map(_.asInstanceOf[StorchGpuTensor])
  def wordEmbeddings: StorchGpuTensor =
    Backend.slice(Backend.add(tensors(0), tensors(1)), 0, 0, wordNames.size).asInstanceOf[StorchGpuTensor]
  def subwordEmbeddings: StorchGpuTensor =
    Backend.slice(Backend.add(tensors(0), tensors(1)), 0, wordNames.size,
      wordNames.size + subwordNames.size).asInstanceOf[StorchGpuTensor]
  def cooccurrences: Map[(String, String), Double] = counts.toMap
  def frequencies: Map[String, Double] = occurrences.toMap
  def frequency(word: String): Double = occurrences.getOrElse(normalize(word), 0.0)
  def subwordFrequency(subword: String): Double =
    occurrences.iterator.collect { case (word, count) if extractSubwords(word).contains(subword) => count }.sum
  def frequency(word: String, context: String): Double = counts.getOrElse((normalize(word), normalize(context)), 0.0)
  def extractSubwords(word: String): Vector[String] = subwordSettings.extract(normalize(word))

  private var ids: Map[String, Int] = wordNames.zipWithIndex.toMap
  private var subwordIds: Map[String, Int] = subwordNames.zipWithIndex.map { case (s, i) => s -> (wordNames.size + i) }.toMap
  def rows(word: String): Vector[Int] = {
    val key = normalize(word)
    Vector(ids.getOrElse(key, throw new NoSuchElementException(s"Unknown word $word"))) ++ extractSubwords(key).map(subwordIds)
  }
  private def combined(indices: Vector[Int]): StorchGpuTensor = {
    require(indices.nonEmpty, "No known embeddings for the requested word or subwords")
    val index = Backend.tensorLong(indices, Seq(indices.size))
    Backend.mulScalar(Backend.sum(Backend.add(
      Backend.indexSelect(tensors(0), 0, index), Backend.indexSelect(tensors(1), 0, index)), 0),
      1.0 / indices.size).asInstanceOf[StorchGpuTensor]
  }
  def lookup(word: String): StorchGpuTensor =
    ids.get(normalize(word)).map(i => combined(Vector(i))).getOrElse(averageSubwords(word))
  def lookupSubword(subword: String): StorchGpuTensor = combined(Vector(subwordIds(subword)))
  def averageSubwords(word: String): StorchGpuTensor =
    combined(extractSubwords(word).flatMap(subwordIds.get))

  def parameters(rows: Vector[Int]): Vector[StorchParameterTensor] = {
    val index = Backend.tensorLong(rows, Seq(rows.size))
    tensors.map(t => new StorchParameterTensor(Backend.indexSelect(t, 0, index)))
  }
  def update(rows: Vector[Int], parameters: Vector[StorchParameterTensor]): Unit = {
    require(parameters.size == 4 && rows.distinct.size == rows.size, "Expected four tables and distinct rows")
    parameters.zip(tensors).foreach { case (p, t) => require(p.value.shape == Seq(rows.size, t.shape(1)), "Table shape mismatch") }
    val updated = tensors.zip(parameters).map { case (table, parameter) =>
      val width = table.shape(1)
      val values = Backend.toDoubleSeq(table).toArray
      val trained = Backend.toDoubleSeq(parameter.value)
      rows.zipWithIndex.foreach { case (row, i) =>
        require(row >= 0 && row < table.shape.head, "Invalid embedding row")
        (0 until width).foreach(d => values(row * width + d) = trained(i * width + d))
      }
      Backend.tensorDouble(values.toIndexedSeq, table.shape)
    }
    tensors = updated
  }

  /** Counts are additive and directed. Supply both directions for a symmetric corpus. */
  def updateFrequencies(pairs: Map[(String, String), Double], words: Map[String, Double] = Map.empty,
                        progress: String => Unit = _ => ()): Unit = {
    //require((pairs.valuesIterator ++ words.valuesIterator).forall(v => v.isFinite && v >= 0), "Counts must be finite and nonnegative")
    val names = (pairs.keysIterator.flatMap(p => Iterator(normalize(p._1), normalize(p._2))) ++ words.keysIterator.map(normalize)).toSet

    val nextWords = (wordNames ++ names.diff(wordNames.toSet).toVector.sorted)
    progress("[Embedding update] [====                ] 20% dictionary")
    val addedWords = nextWords.drop(wordNames.size)
    val addedSubwords = addedWords.par.flatMap(extractSubwords).toSet.seq.toSet
    val nextSubwords = subwordNames ++ addedSubwords.diff(subwordNames.toSet).toVector.sorted
    progress("[Embedding update] [========            ] 40% subwords")
    if (nextWords != wordNames || nextSubwords != subwordNames) {
      val oldKeys = wordNames.map("w:" + _) ++ subwordNames.map("s:" + _)
      val newKeys = nextWords.map("w:" + _) ++ nextSubwords.map("s:" + _)
      val oldIndices = oldKeys.zipWithIndex.toMap
      tensors = tensors.zipWithIndex.map { case (table, index) =>
        val width = table.shape(1)
        val old = Backend.toDoubleSeq(table).toArray
        val values = new Array[Double](newKeys.size * width)
        // Each CPU worker writes a disjoint row; tensor creation stays on the caller thread.
        newKeys.indices.par.foreach { row =>
          oldIndices.get(newKeys(row)) match {
            case Some(previous) => System.arraycopy(old, previous * width, values, row * width, width)
            case None if index < 2 =>
              val random = new Random(13L + index.toLong * newKeys.size + row)
              var d = 0
              while (d < width) {
                values(row * width + d) = (random.nextDouble() - .5) / math.sqrt(dimension)
                d += 1
              }
            case _ => () // Bias rows are already zero.
          }
        }
        val result = Backend.tensorDouble(values.toIndexedSeq, Seq(newKeys.size, width))
        progress(s"[Embedding update] [============        ] table ${index + 1}/4 resized")
        result
      }
      wordNames = nextWords
      subwordNames = nextSubwords
      ids = wordNames.zipWithIndex.toMap
      subwordIds = subwordNames.zipWithIndex.map { case (s, i) => s -> (wordNames.size + i) }.toMap
    }
    progress("[Embedding update] [================    ] 80% merging frequencies")
    pairs.foreach { case ((a, b), n) =>
      val key = (normalize(a), normalize(b))
      counts.update(key, counts.getOrElse(key, 0.0) + n)
    }
    words.foreach { case (word, n) =>
      val key = normalize(word)
      occurrences.update(key, occurrences.getOrElse(key, 0.0) + n)
    }
    progress("[Embedding update] [====================] 100% complete")
  }

  def merge(other: Embedding): Embedding = {
    require(dimension == other.dimension && subwordSettings == other.subwordSettings, "Embedding dimensions and subword settings must match")
    val result = Embedding.empty(dimension, subwordSettings)
    result.updateFrequencies(cooccurrences, frequencies)
    result.updateFrequencies(other.cooccurrences, other.frequencies)
    result.updateFrequencies(Map.empty, (words ++ other.words).map(_ -> 0.0).toMap)
    def keys(e: Embedding) = e.words.map("w:" + _) ++ e.subwords.map("s:" + _)
    val leftKeys = keys(this)
    val rightKeys = keys(other)
    result.tensors = tensors.indices.map { index =>
      val width = tensors(index).shape(1)
      val left = leftKeys.zip(Backend.toDoubleSeq(tensors(index)).grouped(width).toVector).toMap
      val right = rightKeys.zip(Backend.toDoubleSeq(other.tensors(index)).grouped(width).toVector).toMap
      val values = keys(result).flatMap { key =>
        (left.get(key), right.get(key)) match {
          case (Some(a), Some(b)) => a.zip(b).map((x, y) => (x + y) * .5)
          case (Some(a), _) => a
          case (_, Some(b)) => b
          case _ => throw new IllegalStateException(s"Missing merged row $key")
        }
      }
      Backend.tensorDouble(values, Seq(keys(result).size, width))
    }.toVector
    result
  }
  def merge(embeddingFile: String): Embedding = merge(Embedding.load(embeddingFile))

  /** UTF-8 rows contain a word followed by its combined word/context vector. */
  def saveText(embeddingFile: String): Unit = {
    val path = Path.of(embeddingFile).toAbsolutePath
    Files.createDirectories(path.getParent)
    val temporary = Files.createTempFile(path.getParent, ".embedding-text-", ".tmp")
    try {
      Using.resource(Files.newBufferedWriter(temporary, java.nio.charset.StandardCharsets.UTF_8)) { writer =>
        wordNames.foreach { word =>
          require(!word.exists(_.isWhitespace), "Text embedding words cannot contain whitespace")
          writer.write(word)
          Backend.toDoubleSeq(lookup(word)).foreach { value =>
            writer.write(" ")
            writer.write(java.lang.Double.toString(value))
          }
          writer.newLine()
        }
      }
      Files.move(temporary, path, StandardCopyOption.REPLACE_EXISTING)
    } finally Files.deleteIfExists(temporary)
  }

  def save(embeddingFile: String, progress: String => Unit = _ => ()): Unit = {
    val path = Path.of(embeddingFile).toAbsolutePath
    Files.createDirectories(path.getParent)
    val temporary = Files.createTempFile(path.getParent, ".embedding-", ".tmp")
    try {
      progress("[Embedding save] [                    ] 0% preparing tables")
      val tables = tensors.zipWithIndex.map { case (t, index) =>
        val values = Backend.toDoubleSeq(t).toArray
        progress(s"[Embedding save] [${"=" * ((index + 1) * 4)}${" " * (20 - (index + 1) * 4)}] ${(index + 1) * 20}% table ${index + 1}/4")
        values
      }
      val left = new Array[Int](counts.size)
      val right = new Array[Int](counts.size)
      val pairCounts = new Array[Double](counts.size)
      counts.iterator.zipWithIndex.foreach { case (((word, context), count), i) =>
        left(i) = ids(word)
        right(i) = ids(context)
        pairCounts(i) = count
      }
      val payload = PackedSnapshot(2, dimension, subwordSettings, wordNames, subwordNames,
        tables, left, right, pairCounts, wordNames.map(frequency).toArray)
      progress("[Embedding save] [================    ] 80% writing file")
      Using.resource(new ObjectOutputStream(new BufferedOutputStream(Files.newOutputStream(temporary), 1024 * 1024)))(_.writeObject(payload))
      Files.move(temporary, path, StandardCopyOption.REPLACE_EXISTING)
      progress(s"[Embedding save] [====================] 100% saved ${Files.size(path)} bytes")
    } finally Files.deleteIfExists(temporary)
  }
}

object Embedding {
  final case class SubwordSettings(prefixMin: Int = 5, prefixMax: Int = 8, ngramMin: Int = 3, ngramMax: Int = 5, enabled: Boolean = true) extends Serializable {
    require(prefixMin > 0 && prefixMax >= prefixMin && ngramMin > 0 && ngramMax >= ngramMin)
    def extract(word: String): Vector[String] = {
      if (!enabled) return Vector.empty
      val points = word.codePoints().toArray
      require(points.nonEmpty, "Word must be nonempty")
      val prefixes = (prefixMin to math.min(prefixMax, points.length)).map(n => "<" + new String(points, 0, n))
      val bounded = ("<" + word + ">").codePoints().toArray
      val grams = for { n <- ngramMin to ngramMax; i <- 0 to (bounded.length - n) } yield new String(bounded, i, n)
      val result = (prefixes ++ grams).distinct.toVector
      if (result.isEmpty) Vector("<" + word + ">") else result
    }
  }
  private final case class Snapshot(version: Int, dimension: Int, settings: SubwordSettings, words: Vector[String],
    subwords: Vector[String], tensors: Vector[(Vector[Int], Vector[Double])],
    pairs: Map[(String, String), Double], frequencies: Map[String, Double]) extends Serializable

  def normalize(word: String): String = word.toLowerCase(Locale.ROOT)
  def empty(dimension: Int, settings: SubwordSettings = SubwordSettings()): Embedding = {
    require(dimension > 0)
    new Embedding(dimension, settings, Vector.empty, Vector.empty,
      Vector(Backend.zeros(Seq(0, dimension)), Backend.zeros(Seq(0, dimension)), Backend.zeros(Seq(0, 1)), Backend.zeros(Seq(0, 1))),
      mutable.Map.empty, mutable.Map.empty)
  }
  private final case class PackedSnapshot(version: Int, dimension: Int, settings: SubwordSettings,
    words: Vector[String], subwords: Vector[String], tensors: Vector[Array[Double]],
    left: Array[Int], right: Array[Int], counts: Array[Double], frequencies: Array[Double]) extends Serializable

  def load(embeddingFile: String, progress: String => Unit = println): Embedding = {
    progress("[Embedding load] [                    ] 0% reading file")
    val payload = Using.resource(new ObjectInputStream(
      new BufferedInputStream(Files.newInputStream(Path.of(embeddingFile)), 1024 * 1024)))(_.readObject())
    progress("[Embedding load] [========            ] 40% decoded file")
    val (dimension, settings, words, subwords, arrays, pairs, frequencies) = payload match {
      case saved: PackedSnapshot =>
        require(saved.version == 2 && saved.dimension > 0 && saved.tensors.size == 4,
          "Unsupported embedding file")
        require(saved.left.length == saved.right.length && saved.left.length == saved.counts.length &&
          saved.frequencies.length == saved.words.size, "Invalid embedding frequency arrays")
        val counts = mutable.Map.empty[(String, String), Double]
        saved.counts.indices.foreach { i =>
          require(saved.left(i) >= 0 && saved.left(i) < saved.words.size &&
            saved.right(i) >= 0 && saved.right(i) < saved.words.size, "Invalid co-occurrence word index")
          counts.update((saved.words(saved.left(i)), saved.words(saved.right(i))), saved.counts(i))
        }
        (saved.dimension, saved.settings, saved.words, saved.subwords, saved.tensors, counts,
          mutable.Map.from(saved.words.iterator.zip(saved.frequencies.iterator)))
      case saved: Snapshot =>
        require(saved.version == 1 && saved.dimension > 0 && saved.tensors.size == 4, "Unsupported embedding file")
        val size = saved.words.size + saved.subwords.size
        saved.tensors.zipWithIndex.foreach { case ((shape, values), i) =>
          require(shape == Vector(size, if (i < 2) saved.dimension else 1) && shape.product == values.size,
            "Invalid embedding table")
        }
        (saved.dimension, saved.settings, saved.words, saved.subwords, saved.tensors.map(_._2.toArray),
          mutable.Map.from(saved.pairs), mutable.Map.from(saved.frequencies))
      case _ => throw new IllegalArgumentException("Unsupported embedding file")
    }
    progress("[Embedding load] [============        ] 60% restored dictionaries and frequencies")
    val size = words.size + subwords.size
    val tables = arrays.zipWithIndex.map { case (values, i) =>
      val shape = Seq(size, if (i < 2) dimension else 1)
      require(shape.product.toLong == values.length.toLong, "Invalid embedding table")
      val table = Backend.tensorDouble(values.toIndexedSeq, shape)
      progress(s"[Embedding load] table ${i + 1}/4 restored")
      table
    }
    val embedding = new Embedding(dimension, settings, words, subwords, tables, pairs, frequencies)
    progress("[Embedding load] [====================] 100% complete")
    embedding
  }
  /** Text vectors initialize the word table. Context vectors and biases start at zero. */
  def loadText(embeddingFile: String): Embedding = {
    val names = Vector.newBuilder[String]
    val values = Vector.newBuilder[Double]
    val seen = mutable.HashSet.empty[String]
    var dimension = 0
    Using.resource(Source.fromFile(embeddingFile, "UTF-8")) { source =>
      source.getLines().zipWithIndex.foreach { case (line, index) =>
        if (line.trim.nonEmpty) {
          val fields = line.trim.split("""\s+""")
          require(fields.length >= 2, s"Missing vector on line ${index + 1}")
          val word = normalize(fields.head)
          require(seen.add(word), s"Duplicate word '$word' on line ${index + 1}")
          val vector = fields.tail.map { field =>
            val value = field.toDouble
            require(value.isFinite, s"Invalid vector on line ${index + 1}")
            value
          }
          if (dimension == 0) dimension = vector.length
          require(vector.length == dimension, s"Vector dimension mismatch on line ${index + 1}")
          names += word
          values ++= vector
        }
      }
    }
    require(dimension > 0, "Text embedding file is empty")
    val words = names.result()
    new Embedding(dimension, SubwordSettings(enabled = false), words, Vector.empty,
      Vector(Backend.tensorDouble(values.result(), Seq(words.size, dimension)),
        Backend.zeros(Seq(words.size, dimension)), Backend.zeros(Seq(words.size, 1)), Backend.zeros(Seq(words.size, 1))),
      mutable.Map.empty, mutable.Map.empty)
  }

  def merge(first: String, second: String, output: String): Embedding = {
    val merged = load(first).merge(load(second))
    merged.save(output)
    merged
  }

  final case class CountingSettings(window: Int = 2, sentencesPerBatch: Int = 4, groupSize: Int = 64,
    start: Int = 0, limit: Int = 10000) {
    require(window > 0 && sentencesPerBatch > 0 && groupSize > 0 && start >= 0 && limit >= 0)
  }
  final case class Counts(pairs: Map[(String, String), Double], words: Map[String, Double]) extends Serializable
  private val tokenPattern = """[\p{L}\p{N}][\p{L}\p{M}\p{N}]*""".r
  def count(sentences: Vector[String], window: Int): Counts = {
    val pairs = mutable.Map.empty[(String, String), Double]
    val words = mutable.Map.empty[String, Double]
    sentences.foreach { sentence =>
      val tokens = tokenPattern.findAllIn(normalize(sentence)).toVector
      tokens.foreach(word => words.update(word, words.getOrElse(word, 0.0) + 1))
      for { i <- tokens.indices; j <- (i + 1) until math.min(i + window + 1, tokens.size) } {
        val pair = (tokens(i), tokens(j))
        val weight = 1.0 / (j - i)
        Vector(pair, pair.swap).foreach(p => pairs.update(p, pairs.getOrElse(p, 0.0) + weight))
      }
    }
    Counts(pairs.toMap, words.toMap)
  }
  def withBatches(file: String, settings: CountingSettings)(use: Iterator[Vector[String]] => Unit): Unit =
    Using.resource(Source.fromFile(file, "UTF-8")) { source =>
      use(source.getLines().drop(settings.start).take(settings.limit).filter(_.trim.nonEmpty).grouped(settings.sentencesPerBatch).map(_.toVector))
    }
  private final case class InlineCounter(window: Int)
    extends DistributedContextFunction[Vector[String], Counts] {
    override def apply(context: org.apache.ignite.compute.JobExecutionContext, sentences: Vector[String]): Counts =
      count(sentences, window)
  }

  sealed trait Builder {
    def dimension: Int
    def subwordSettings: SubwordSettings
    def counting: CountingSettings
    def useSubwords: Boolean
    def embeddingFile: String
    protected def countGroup(group: Vector[Vector[String]]): Vector[Counts]
    def build(file: String, progress: String => Unit = println): Embedding = {
      val embedding = if (Files.exists(Path.of(embeddingFile))) {
        val saved = load(embeddingFile, progress)
        require(saved.dimension == dimension, "Saved embedding dimension does not match builder")
        require(saved.subwordSettings == subwordSettings.copy(enabled = useSubwords),
          "Saved subword settings do not match builder")
        progress(s"[Embedding] Loaded embeddings, dictionary and frequencies from $embeddingFile; counting additional sentences")
        saved
      } else empty(dimension, subwordSettings.copy(enabled = useSubwords))
      val allPairs = mutable.Map.empty[(String, String), Double]
      val allWords = mutable.Map.empty[String, Double]
      var sentences = 0L
      progress("[Embedding counting] 0 sentences")
      withBatches(file, counting) { batches =>
        batches.grouped(counting.groupSize).foreach { group =>
          countGroup(group.toVector).foreach { result =>
            result.pairs.foreach((p, n) => allPairs.update(p, allPairs.getOrElse(p, 0.0) + n))
            result.words.foreach((w, n) => allWords.update(w, allWords.getOrElse(w, 0.0) + n))
          }
          sentences += group.iterator.map(_.size.toLong).sum
          progress(s"[Embedding counting] $sentences sentences, ${allWords.size} words, ${allPairs.size} co-occurrences")
        }
      }
      embedding.updateFrequencies(allPairs.toMap, allWords.toMap, progress)
      embedding.save(embeddingFile, progress)
      embedding
    }
  }
  final case class SequentialBuilder(dimension: Int, subwordSettings: SubwordSettings = SubwordSettings(),
    counting: CountingSettings = CountingSettings(), useSubwords: Boolean = true,
    embeddingFile: String = "resources/embeddings/glove.embedding") extends Builder {
    override protected def countGroup(group: Vector[Vector[String]]): Vector[Counts] = group.map(count(_, counting.window))
  }
  final case class DistributedBuilder(dimension: Int, execution: DistributedExecutionSettings,
    subwordSettings: SubwordSettings = SubwordSettings(), counting: CountingSettings = CountingSettings(), useSubwords: Boolean = true,
    embeddingFile: String = "resources/embeddings/glove.embedding") extends Builder {
    override protected def countGroup(group: Vector[Vector[String]]): Vector[Counts] = {
      if (execution.forceIgnite) {
        val nodes = IgniteDistributedRuntime.computeNodes(execution.cluster)
        require(nodes.nonEmpty, "Distributed counting requires an Ignite node")
        IgniteDistributedRuntime.runInlineOnNodes(execution.cluster, nodes, group, InlineCounter(counting.window))
      } else group.map(count(_, counting.window))
    }
  }
}
