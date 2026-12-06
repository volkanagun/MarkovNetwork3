package crf.demo

import crf.distributed.*
import nlp.embeddings.Embedding

import java.nio.file.{Files, Path}

/**
 * Run with no arguments for resources/sentences/sentences-tr.txt, or pass a UTF-8 corpus path.
 * Use one sentence per line.
 * Uses local Ignite executors at 192.168.0.105:10800 and the peer at 192.168.0.203:10800.
 * Override GLOVE_IGNITE_ADDRESSES with comma-separated host:port endpoints, or set it empty for local execution.
 * Set CRF_TENSOR_DEVICE to auto, cpu, or cuda on each node and the driver.
 * The cluster must have markovnetwork3-distributed:1.0.23, or set GLOVE_IGNITE_DEPLOYMENT_VERSION.
 */
object DemoDistributedGlove {
  private val embeddingDim = 8
  private val windowSize = 5
  private val xMax = 10.0
  private val alpha = 0.75
  private val maxIterations = 1
  private val sentencesPerBatch = 2
  private val countingGroupSize = 128
  private val sentenceBatchesPerUpdate = 4
  private val sentenceLimit = 500000
  private val trainerParallelism = 8
  private val defaultCorpus = Path.of("resources", "sentences", "sentences-tr.txt")
  private val defaultIgniteAddresses = Vector(
    "192.168.0.105:10800", "192.168.0.203:10800"
  )

  def main(args: Array[String]): Unit = {
    require(args.length <= 1, "Usage: DemoDistributedGlove [corpus-file]")
    val corpus = args.headOption.map(Path.of(_)).getOrElse(defaultCorpus)

    val addresses = sys.env.get("GLOVE_IGNITE_ADDRESSES")
      .map(_.split(",").toVector.map(_.trim).filter(_.nonEmpty))
      .getOrElse(defaultIgniteAddresses)
    val deploymentVersion = sys.env.getOrElse("GLOVE_IGNITE_DEPLOYMENT_VERSION", "1.0.23")
    val settings = DistributedExecutionSettings(
      cluster = IgniteClusterSettings.client(
        addresses,
        clientName = "crf-demo-distributed-glove",
        deploymentVersion = deploymentVersion
      ),
      forceIgnite = addresses.nonEmpty,
      allowLocalFallback = addresses.isEmpty
    )
    val console = System.out
    val errors = System.err
    val logPath = Path.of("resources", "cluster", "work", "glove-driver.log")
    Files.createDirectories(logPath.getParent)
    val log = new java.io.PrintStream(Files.newOutputStream(logPath), true, "UTF-8")
    val started = System.nanoTime()
    val lock = new Object
    var phase = "loading"
    var completed = 0L
    var total = sys.env.get("GLOVE_SENTENCE_LIMIT").map(_.toLong).getOrElse(sentenceLimit.toLong)
    var recentLoss = Double.NaN
    def render(): Unit = lock.synchronized {
      if (phase == "training" || phase == "counting") {
        val fraction = if (total > 0) math.min(1.0, completed.toDouble / total) else 0.0
        val filled = (fraction * 30).toInt
        val bar = "=" * filled + " " * (30 - filled)
        val elapsed = (System.nanoTime() - started) / 1e9
        val loss = if (recentLoss.isNaN) "--" else f"$recentLoss%.6f"
        console.print(f"\r$phase%-12s [$bar] ${fraction * 100}%5.1f%% sentences=$completed%d/$total%d elapsed=$elapsed%.1fs loss=$loss%-12s   ")
        console.flush()
      }
    }
    val timer = java.util.concurrent.Executors.newSingleThreadScheduledExecutor()
    System.setOut(log)
    System.setErr(log)
    // JUL console handlers may retain the original stderr, so route their records to the log too.
    val rootLogger = java.util.logging.Logger.getLogger("")
    val handlers = rootLogger.getHandlers
    handlers.foreach(rootLogger.removeHandler)
    val handler = new java.util.logging.StreamHandler(log, new java.util.logging.SimpleFormatter()) {
      override def publish(record: java.util.logging.LogRecord): Unit = { super.publish(record); flush() }
    }
    rootLogger.addHandler(handler)
    timer.scheduleAtFixedRate(() => render(), 0, 250, java.util.concurrent.TimeUnit.MILLISECONDS)
    try scala.Console.withOut(log) { scala.Console.withErr(log) {
      val counting = Embedding.CountingSettings(window = windowSize, sentencesPerBatch = sentencesPerBatch,
        groupSize = countingGroupSize,
        limit = sys.env.get("GLOVE_SENTENCE_LIMIT").map(_.toInt).getOrElse(sentenceLimit))
      val embeddingFile = sys.env.getOrElse("GLOVE_EMBEDDING_FILE", "resources/embeddings/glove.embedding")
      val builder: Embedding.Builder =
        if (addresses.nonEmpty) Embedding.DistributedBuilder(embeddingDim, settings, counting = counting, embeddingFile = embeddingFile)
        else Embedding.SequentialBuilder(embeddingDim, counting = counting, embeddingFile = embeddingFile)
      val embedding = builder.build(corpus.toString, message => {
        lock.synchronized {
          if (message.startsWith("[Embedding counting]")) {
            phase = "counting"
            completed = message.stripPrefix("[Embedding counting] ").takeWhile(_.isDigit).toLong
            render()
          } else {
            if (phase == "counting") {
              total = completed
              render()
              console.println()
            }
            phase = if (message.startsWith("[Embedding save]")) "saving" else "loading"
            console.println(message)
          }
        }
      })
      lock.synchronized { total = completed; completed = 0; phase = "training" }
      EmbeddingGloveTrainer.train(embedding, corpus.toString, counting, settings,
        EmbeddingGloveTrainer.Settings(maxIterations, xMax, alpha, trainerParallelism, sentenceBatchesPerUpdate),
        onBatch = (sentences, loss) => lock.synchronized {
          completed += sentences
          if (!loss.isNaN) recentLoss = loss
        }, verbose = true)
      lock.synchronized { render(); phase = "saving" }

      val outputDirectory = Path.of("resources", "embeddings")
      Files.createDirectories(outputDirectory)
      val output = Path.of(builder.embeddingFile)
      embedding.save(output.toString)
      embedding.saveText(output.toString.stripSuffix(".embedding") + ".txt")
      lock.synchronized { phase = "done" }
    }} finally {
      try IgniteDistributedRuntime.shutdown(settings.cluster)
      finally {
        timer.shutdownNow()
        rootLogger.removeHandler(handler)
        handler.flush()
        handlers.foreach(rootLogger.addHandler)
        System.setOut(console)
        System.setErr(errors)
        render()
        log.close()
      }
    }
  }

}
