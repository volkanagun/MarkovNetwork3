package nlp.embeddings

import crf.distributed.*
import nlp.util.Progress
import crf.tensor.{Backend, StorchGpuTensor, StorchParameterTensor, Tensor}
import java.io.*
import java.nio.file.{Files, Path, StandardCopyOption}
import java.util.Locale
import scala.collection.mutable
import scala.collection.parallel.CollectionConverters.*
import scala.io.Source
import scala.util.{Random, Using}

final class Embedding private[embeddings] (
    val dimension: Int,
    val subwordSettings: Embedding.SubwordSettings,
    private[embeddings] var wordNames: Vector[String],
    private[embeddings] var subwordNames: Vector[String],
    private[embeddings] var tensors: Vector[Tensor],
    private[embeddings] val counts: mutable.Map[(String, String), Double],
    private[embeddings] val occurrences: mutable.Map[String, Double]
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

  /** Shares the resident table storage; optimizer updates are immediately visible to lookup/save.
    * Create after vocabulary growth, and keep these parameters for the whole training pass.
    */
  def residentParameters: Vector[StorchParameterTensor] =
    tensors.map(table => new StorchParameterTensor(table))
  def update(rows: Vector[Int], parameters: Vector[StorchParameterTensor]): Unit = {
    require(parameters.size == 4 && rows.distinct.size == rows.size, "Expected four tables and distinct rows")
    parameters.zip(tensors).foreach { case (p, t) => require(p.value.shape == Seq(rows.size, t.shape(1)), "Table shape mismatch") }
    rows.foreach(row => require(row >= 0 && row < wordNames.size + subwordNames.size, "Invalid embedding row"))
    tensors.zip(parameters).foreach { case (table, parameter) =>
      var start = 0
      while (start < rows.size) {
        var end = start + 1
        while (end < rows.size && rows(end) == rows(end - 1) + 1) end += 1
        Backend.copyRows(table, rows(start), parameter.value, start, end - start)
        start = end
      }
    }
  }

  /** Counts are additive and directed. Supply both directions for a symmetric corpus. */
  def updateFrequencies(pairs: scala.collection.Map[(String, String), Double], words: scala.collection.Map[String, Double] = Map.empty,
                        progress: Progress = Progress.Silent): Unit = {
    pairs.foreach { case (pair @ (a, b), n) =>
      val left = normalize(a)
      val right = normalize(b)
      val key = if (left == a && right == b) pair else (left, right)
      counts.update(key, counts.getOrElse(key, 0.0) + n)
    }
    words.foreach { case (word, n) =>
      val key = normalize(word)
      occurrences.update(key, occurrences.getOrElse(key, 0.0) + n)
    }
    refreshVocabulary(progress)
  }

  /** Counts are already owned by this embedding; do not duplicate them while growing its dictionary. */
  private[embeddings] def refreshVocabulary(progress: Progress): Unit = {
    val names = (counts.keysIterator.flatMap(p => Iterator(normalize(p._1), normalize(p._2))) ++ occurrences.keysIterator.map(normalize)).toSet

    val nextWords = (wordNames ++ names.diff(wordNames.toSet).toVector.sorted)
    progress.message("[Embedding update] [====                ] 20% dictionary")
    val addedWords = nextWords.drop(wordNames.size)
    val addedSubwords = addedWords.par.flatMap(extractSubwords).toSet.seq.toSet
    val nextSubwords = subwordNames ++ addedSubwords.diff(subwordNames.toSet).toVector.sorted
    progress.message("[Embedding update] [========            ] 40% subwords")
    if (nextWords != wordNames || nextSubwords != subwordNames) {
      val size = nextWords.size + nextSubwords.size
      tensors = tensors.zipWithIndex.map { case (table, index) =>
        val width = table.shape(1)
        val result = Backend.zeros(Seq(size, width))
        Backend.copyRows(result, 0, table, 0, wordNames.size)
        Backend.copyRows(result, nextWords.size, table, wordNames.size, subwordNames.size)
        if (index < 2) {
          val chunkRows = math.max(1, 65536 / width)
          val ranges = Seq((wordNames.size, nextWords.size),
            (nextWords.size + subwordNames.size, size))
          ranges.foreach { case (from, until) =>
            var start = from
            while (start < until) {
              val end = math.min(until.toLong, start.toLong + chunkRows).toInt
              val values = new Array[Double]((end - start) * width)
              (start until end).par.foreach { row =>
                val random = new Random(13L + index.toLong * size + row)
                var d = 0
                while (d < width) {
                  values((row - start) * width + d) = (random.nextDouble() - .5) / math.sqrt(dimension)
                  d += 1
                }
              }
              val chunk = Backend.tensorDouble(values.toIndexedSeq, Seq(end - start, width))
              Backend.copyRows(result, start, chunk, 0, end - start)
              progress.message(s"[Embedding update] table ${index + 1}/4 new rows ${end - from}/${until - from}")
              start = end
            }
          }
        }
        progress.message(s"[Embedding update] [============        ] table ${index + 1}/4 resized")
        result
      }
      wordNames = nextWords
      subwordNames = nextSubwords
      ids = wordNames.zipWithIndex.toMap
      subwordIds = subwordNames.zipWithIndex.map { case (s, i) => s -> (wordNames.size + i) }.toMap
    }
    progress.message("[Embedding update] [====================] 100% complete")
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

  def save(embeddingFile: String, progress: Progress = Progress.Silent): Unit =
    EmbeddingFile.saveUpdated(embeddingFile, this, progress)

}

object Embedding {
  // Java-serialized format used before EMB3. Keep the original class name and shape for deserialization.
  private[embeddings] final case class PackedSnapshot(version: Int, dimension: Int, settings: SubwordSettings,
    words: Vector[String], subwords: Vector[String], tensors: Vector[Array[Double]],
    left: Array[Int], right: Array[Int], counts: Array[Double], frequencies: Array[Double]) extends Serializable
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
  def normalize(word: String): String = word.toLowerCase(Locale.ROOT)
  def empty(dimension: Int, settings: SubwordSettings = SubwordSettings()): Embedding = {
    require(dimension > 0)
    new Embedding(dimension, settings, Vector.empty, Vector.empty,
      Vector(Backend.zeros(Seq(0, dimension)), Backend.zeros(Seq(0, dimension)), Backend.zeros(Seq(0, 1)), Backend.zeros(Seq(0, 1))),
      mutable.Map.empty, mutable.Map.empty)
  }
  def load(embeddingFile: String, progress: Progress = Progress.Messages): Embedding =
    EmbeddingFile.loadAll(embeddingFile, progress)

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
    def build(file: String, progress: Progress = Progress.Messages): Embedding = {
      val embedding = if (Files.exists(Path.of(embeddingFile))) {
        val saved = load(embeddingFile, progress)
        require(saved.dimension == dimension, "Saved embedding dimension does not match builder")
        require(saved.subwordSettings == subwordSettings.copy(enabled = useSubwords),
          "Saved subword settings do not match builder")
        progress.message(s"[Embedding] Loaded embeddings, dictionary and frequencies from $embeddingFile; counting additional sentences")
        saved
      } else empty(dimension, subwordSettings.copy(enabled = useSubwords))
      // Accumulate directly in the loaded model instead of keeping another corpus-sized map.
      val allPairs = embedding.counts
      val allWords = embedding.occurrences
      var sentences = 0L
      progress.start("counting", counting.limit)
      withBatches(file, counting) { batches =>
        batches.grouped(counting.groupSize).foreach { group =>
          countGroup(group.toVector).foreach { result =>
            result.pairs.foreach((p, n) => allPairs.update(p, allPairs.getOrElse(p, 0.0) + n))
            result.words.foreach((w, n) => allWords.update(w, allWords.getOrElse(w, 0.0) + n))
          }
          sentences += group.iterator.map(_.size.toLong).sum
          progress.update(sentences)
        }
      }
      progress.finish()
      embedding.refreshVocabulary(progress)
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
