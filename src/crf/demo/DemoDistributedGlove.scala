package crf.demo

import crf.distributed.*
import crf.tensor.Backend
import nlp.embeddings.Embedding

import java.nio.file.{Files, Path}

/**
 * Run with no arguments for resources/sentences/sentences-tr.txt, or pass a UTF-8 corpus path.
 * Use one sentence per line.
 * Uses local Ignite executors at 192.168.0.105:10800 and the peer at 192.168.0.203:10800.
 * Override GLOVE_IGNITE_ADDRESSES with comma-separated host:port endpoints, or set it empty for local execution.
 * Set CRF_TENSOR_DEVICE to auto, cpu, or cuda on each node and the driver.
 * The cluster must have markovnetwork3-distributed:1.0.10, or set GLOVE_IGNITE_DEPLOYMENT_VERSION.
 */
object DemoDistributedGlove {
  private val embeddingDim = 8
  private val windowSize = 5
  private val xMax = 10.0
  private val alpha = 0.75
  private val maxIterations = 1
  private val sentencesPerBatch = 6
  private val countingGroupSize = 128
  private val sentenceBatchesPerUpdate = 8
  private val sentenceLimit = 5000
  private val trainerParallelism = 24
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
    val deploymentVersion = sys.env.getOrElse("GLOVE_IGNITE_DEPLOYMENT_VERSION", "1.0.10")
    val settings = DistributedExecutionSettings(
      cluster = IgniteClusterSettings.client(
        addresses,
        clientName = "crf-demo-distributed-glove",
        deploymentVersion = deploymentVersion
      ),
      forceIgnite = addresses.nonEmpty,
      allowLocalFallback = addresses.isEmpty
    )
    try {
      val counting = Embedding.CountingSettings(window = windowSize, sentencesPerBatch = sentencesPerBatch,
        groupSize = countingGroupSize,
        limit = sentenceLimit)
      val builder: Embedding.Builder =
        if (addresses.nonEmpty) Embedding.DistributedBuilder(embeddingDim, settings, counting = counting)
        else Embedding.SequentialBuilder(embeddingDim, counting = counting)
      val embedding = builder.build(corpus.toString)
      EmbeddingGloveTrainer.train(embedding, corpus.toString, counting, settings,
        EmbeddingGloveTrainer.Settings(maxIterations, xMax, alpha, trainerParallelism,  sentenceBatchesPerUpdate))

      val outputDirectory = Path.of("resources", "embeddings")
      Files.createDirectories(outputDirectory)
      val output = Path.of(builder.embeddingFile)
      embedding.save(output.toString)
      embedding.saveText(output.toString.stripSuffix(".embedding") + ".txt")
      println(s"Saved embeddings and frequencies to ${output.toAbsolutePath}")
      embedding.words.take(5).foreach { word =>
        val vector = Backend.toDoubleSeq(embedding.lookup(word)).map(value => f"$value%.4f").mkString("[", ", ", "]")
        println(s"$word: $vector")
      }
    } finally IgniteDistributedRuntime.shutdown(settings.cluster)
  }

}
