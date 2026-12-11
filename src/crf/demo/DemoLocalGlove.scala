package crf.demo

import crf.factor.GloveFactor
import crf.model.FactorGraphModel
import crf.train.{LBFGSTrainer, LBFGSTrainerSettings, TrainingLogger}
import nlp.embeddings.{Embedding, EmbeddingFile}
import nlp.util.ConsoleProgress
import java.io.PrintStream
import java.lang.management.ManagementFactory
import java.util.concurrent.ForkJoinPool
import org.bytedeco.javacpp.PointerScope
import java.nio.file.{Files, Path}
import scala.collection.mutable
import scala.io.Source

/** Local CUDA training over a streamed corpus range. No Ignite connection is created. */
object DemoLocalGlove {
  private val dimension = 8
  private val window = 5
  // Co-occurrence counts are weighted by inverse word distance.
  private val minimumPairFrequency = sys.env.getOrElse("GLOVE_MIN_PAIR_FREQUENCY", "7.0").toDouble
  private val start = sys.env.getOrElse("GLOVE_SENTENCE_START", "4200000").toInt
  private val limit = sys.env.getOrElse("GLOVE_SENTENCE_LIMIT", "300000").toInt
  private val batchSize = sys.env.getOrElse("GLOVE_LOCAL_BATCH_SENTENCES", "1024").toInt
  private val defaultWorkers = math.max(1, math.min(6, Runtime.getRuntime.availableProcessors()))
  private val workers = sys.env.getOrElse("GLOVE_LOCAL_WORKERS", defaultWorkers.toString).toInt
  private val iterations = sys.env.getOrElse("GLOVE_ITERATIONS", "1").toInt
  private val embeddingFile = sys.env.getOrElse("GLOVE_EMBEDDING_FILE", "resources/embeddings/glove.embedding")

  def main(args: Array[String]): Unit = {
    relaunchWithNativeRuntime(args)
    configureBackend()
    val console = System.out
    val errors = System.err
    val logPath = Path.of(sys.env.getOrElse("GLOVE_LOG_FILE", "resources/cluster/work/glove-local-driver.log")).toAbsolutePath
    Files.createDirectories(logPath.getParent)
    val log = new PrintStream(Files.newOutputStream(logPath), true, "UTF-8")
    val progress = new ConsoleProgress(console)
    val root = java.util.logging.Logger.getLogger("")
    val handlers = root.getHandlers
    for (handler <- handlers) root.removeHandler(handler)
    System.setOut(log)
    System.setErr(log)
    try {
      require(args.length <= 1, "Usage: DemoLocalGlove [corpus-file]")
      require(start >= 0 && limit > 0 && batchSize > 0 && workers > 0 && iterations > 0)
      require(minimumPairFrequency.isFinite && minimumPairFrequency > 0,
        "GLOVE_MIN_PAIR_FREQUENCY must be finite and positive")
      val corpus = args.headOption.getOrElse("resources/sentences/sentences-tr.txt")
      val counts = countCorpus(corpus, progress)
      val embedding = EmbeddingFile.loadSelected(embeddingFile, counts.words.keySet.toSet,
        counts.pairs.keySet.toSet, dimension, Embedding.SubwordSettings(), progress)
      embedding.updateFrequencies(counts.pairs, counts.words, progress)
      counts.pairs.clear()
      counts.words.clear()
      trainCorpus(corpus, embedding, counts.sentences, progress)
      EmbeddingFile.saveUpdated(embeddingFile, embedding, progress)
    } finally {
      progress.close()
      System.setOut(console)
      System.setErr(errors)
      for (handler <- handlers) root.addHandler(handler)
      log.close()
    }
  }

  private def relaunchWithNativeRuntime(args: Array[String]): Unit = {
    val windows = System.getProperty("os.name").toLowerCase(java.util.Locale.ROOT).contains("windows")
    if (!windows || Runtime.version().feature() >= 21) return
    val home = sys.env.get("CRF_NATIVE_JAVA_HOME").map(Path.of(_)).getOrElse(
      Path.of(sys.env.getOrElse("ProgramFiles", "C:\\Program Files"),
        "JetBrains", "IntelliJ IDEA 2026.3", "jbr"))
    val javaExecutable = home.resolve("bin").resolve("java.exe")
    require(Files.isRegularFile(javaExecutable),
      s"PyTorch needs a newer Windows Java runtime. Set CRF_NATIVE_JAVA_HOME to a compatible JDK (missing $javaExecutable)")
    val command = new java.util.ArrayList[String]()
    command.add(javaExecutable.toString)
    val arguments = ManagementFactory.getRuntimeMXBean.getInputArguments.iterator()
    while (arguments.hasNext) {
      val argument = arguments.next()
      if (!argument.startsWith("-agentlib:jdwp") && !argument.startsWith("-Xrunjdwp"))
        command.add(argument)
    }
    command.add("-cp")
    command.add(System.getProperty("java.class.path"))
    command.add("crf.demo.DemoLocalGlove")
    args.foreach(command.add)
    System.err.println(s"Relaunching DemoLocalGlove with $javaExecutable for Windows PyTorch")
    val exitCode = new ProcessBuilder(command).inheritIO().start().waitFor()
    System.exit(exitCode)
  }

  private final class CorpusCounts {
    val words = mutable.Map.empty[String, Double]
    val pairs = mutable.Map.empty[(String, String), Double]
    var sentences = 0L
  }

  private def nonempty(sentence: String): Boolean = sentence.trim.nonEmpty
  private def sentences(source: Source): Iterator[String] =
    source.getLines().drop(start).take(limit).filter(nonempty)

  private def countCorpus(corpus: String, progress: ConsoleProgress): CorpusCounts = {
    val result = new CorpusCounts
    val source = Source.fromFile(corpus, "UTF-8")
    progress.start("counting", limit)
    try {
      for (batch <- sentences(source).grouped(64)) {
        val counted = Embedding.count(batch.toVector, window)
        for ((word, count) <- counted.words) result.words.update(word, result.words.getOrElse(word, 0.0) + count)
        for ((pair, count) <- counted.pairs) result.pairs.update(pair, result.pairs.getOrElse(pair, 0.0) + count)
        result.sentences += batch.size
        progress.update(result.sentences)
      }
    } finally source.close()
    progress.finish()
    result
  }

  private def trainCorpus(corpus: String, embedding: Embedding, total: Long, progress: ConsoleProgress): Unit = {
    val settings = LBFGSTrainerSettings(
      maxIterations = iterations, logger = TrainingLogger.Silent)
    val trainer = new LBFGSTrainer(settings)
    def frequentPair(pair: (String, String)): Boolean =
      embedding.frequency(pair._1, pair._2) >= minimumPairFrequency
    // These parameters share the corpus-selected CUDA tables. Batches carry indices only.
    val model = new FactorGraphModel
    for (parameter <- embedding.residentParameters) model.addParameter(parameter)
    val rows = Vector.range(0, embedding.words.size + embedding.subwords.size)
    val source = Source.fromFile(corpus, "UTF-8")
    var completed = 0L
    progress.start("training", total)
    try {
      for (sentences <- sentences(source).grouped(batchSize)) {
        val counted = Embedding.count(sentences.toVector, window).pairs
        val pairs = counted.keysIterator.filter(frequentPair).toVector
        if (pairs.nonEmpty) trainBatch(embedding, pairs, model, rows,
          trainer, progress, completed + sentences.size)
        completed += sentences.size
        progress.update(completed)
      }
    } finally source.close()
    progress.finish()
  }

  private def trainBatch(embedding: Embedding, pairs: Vector[(String, String)],
                         model: FactorGraphModel, rows: Vector[Int],
                         trainer: LBFGSTrainer, progress: ConsoleProgress, completed: Long): Unit = {
    val records = Vector.newBuilder[GloveFactor.IndexedCooccurrence]
    for ((word, context) <- pairs) {
      val wordRows = embedding.rows(word)
      val contextRows = embedding.rows(context)
      val count = embedding.frequency(word, context)
      val factor = GloveFactor.IndexedCooccurrence(wordRows, contextRows,
        math.log(count), math.pow(math.min(count / 10.0, 1.0), 0.75))
      records += factor
    }
    val scope = new PointerScope()
    val pool = new ForkJoinPool(workers)
    try {
      val cooccurrences = records.result()
      val example = new GloveFactor.IndexedExample(model, cooccurrences, rows, pool)
      val examples = Vector(example)
      val report = trainer.trainExamples(model, examples)
      progress.update(completed, report.losses.last)
    } finally {
      pool.shutdown()
      scope.close()
    }
  }

  private def configureBackend(): Unit = {
    val windows = System.getProperty("os.name").toLowerCase(java.util.Locale.ROOT).contains("windows")
    if (!sys.props.contains("crf.tensor.device")) System.setProperty("crf.tensor.device", if (windows) "cpu" else "auto")
    if (!windows && !sys.props.contains("org.bytedeco.javacpp.platform.extension"))
      System.setProperty("org.bytedeco.javacpp.platform.extension", "-gpu")
    if (!windows && sys.env.getOrElse("CRF_TENSOR_DEVICE", sys.props("crf.tensor.device")) != "cpu") {
      val directory = Path.of("resources", "cluster", "work", "runtime", "cuda-lib")
      for (name <- Seq("libcublasLt.so.12", "libcublas.so.12")) {
        val library = directory.resolve(name).toAbsolutePath
        if (Files.isRegularFile(library)) System.load(library.toString)
      }
    }
  }
}
