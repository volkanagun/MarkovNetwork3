package crf.demo

import crf.distributed.*
import crf.factor.GloveFactor
import crf.model.*
import crf.tensor.Backend
import crf.train.SupervisedNeuralExample
import crf.variable.*

import java.util.Locale
import scala.collection.mutable
import scala.util.Random

/**
 * Run with no arguments for the sample corpus, or pass each sentence as a quoted argument.
 * Set GLOVE_IGNITE_ADDRESSES to comma-separated host:port endpoints for cluster execution.
 * The cluster must have this build deployed as markovnetwork3-distributed:1.0.0.
 */
object DemoDistributedGlove {
  private val embeddingDim = 8
  private val windowSize = 2
  private val xMax = 10.0
  private val alpha = 0.75
  private val maxIterations = 40
  private val tokenPattern = """[\p{L}\p{N}][\p{L}\p{M}\p{N}]*""".r
  private val sampleSentences = Vector(
    "cats chase mice at night",
    "dogs chase mice at night",
    "cats are playful pets",
    "dogs are loyal pets",
    "cats and dogs live with people",
    "apples grow on trees",
    "pears grow on trees",
    "apples are sweet fruit",
    "pears are juicy fruit",
    "apples and pears ripen in autumn"
  )

  private final case class Cooccurrence(word: Int, context: Int, count: Double)

  def main(args: Array[String]): Unit = {
    val sentences = if (args.isEmpty) sampleSentences else args.toVector
    val tokens = sentences.map(sentence => tokenPattern.findAllIn(sentence.toLowerCase(Locale.ROOT)).toVector)
    val vocabulary = tokens.flatten.distinct.sorted
    val wordIds = vocabulary.zipWithIndex.toMap
    val examples = cooccurrences(tokens.map(_.map(wordIds)))
    require(examples.nonEmpty, "Provide at least one sentence with two or more tokens")

    val random = new Random(13L)
    val wordVectors = embeddingTable(vocabulary.size, random)
    val contextVectors = embeddingTable(vocabulary.size, random)
    val biasShape = Seq(vocabulary.size, 1)
    val wordBias = LookupTensorStateTemplate.fromTensor[GloveFactor](Backend.zeros(biasShape), Seq(1))
    val contextBias = LookupTensorStateTemplate.fromTensor[GloveFactor](Backend.zeros(biasShape), Seq(1))

    val template = new ModelTemplate[Cooccurrence, GloveFactor]()({ builder =>
      val example = builder.example
      val factor = new GloveFactor(
        builder.lookup(example.word, wordVectors),
        builder.lookup(example.context, contextVectors),
        builder.lookup(example.word, wordBias),
        builder.lookup(example.context, contextBias),
        builder.observedTensor(Backend.zeros(Seq(1)), TensorDomain(Seq(1))),
        math.pow(math.min(example.count / xMax, 1.0), alpha)
      )
      builder.addFactor(factor)
    }).withSubtemplates(wordVectors, contextVectors, wordBias, contextBias)

    val addresses = sys.env.getOrElse("GLOVE_IGNITE_ADDRESSES", "").split(",").toVector.map(_.trim).filter(_.nonEmpty)
    val settings = DistributedExecutionSettings(
      cluster = IgniteClusterSettings.client(addresses, clientName = "crf-demo-distributed-glove"),
      forceIgnite = addresses.nonEmpty,
      allowLocalFallback = addresses.isEmpty
    )
    val distributedTemplate = new DistributedModelTemplate(template, settings)
    val trainer = new DistributedLBFGSTrainer(DistributedLBFGSTrainerSettings(
      distributed = settings,
      maxIterations = maxIterations,
      batchSize = 16
    ))

    try {
      val workload = distributedTemplate.prepareSupervisedNeuralWorkload(examples, expectedRuns = maxIterations) {
        (example, factor) =>
          SupervisedNeuralExample(
            model = template.sharedModel,
            tensorTargets = Map(factor.outputVariable -> Backend.tensorDouble(Seq(math.log(example.count)), Seq(1)))
          )
      }
      try {
        println(s"${sentences.size} sentences, ${vocabulary.size} words, ${examples.size} nonzero co-occurrences")
        println(s"Execution mode: ${workload.executionMode}")
        val report = trainer.trainPrepared(template.sharedModel, workload)
        println(f"GloVe weighted loss: ${report.losses.head}%.6g -> ${report.losses.last}%.6g")

        val vectors = Backend.add(wordVectors.source.value, contextVectors.source.value)
        val embeddings = Backend.toDoubleSeq(vectors).grouped(embeddingDim).toVector
        println("Sample embeddings (word + context)")
        vocabulary.zip(embeddings).take(5).foreach { case (word, vector) =>
          println(s"$word: ${vector.map(value => f"$value%.4f").mkString("[", ", ", "]")}")
        }
      } finally workload.close()
    } finally IgniteDistributedRuntime.shutdown(settings.cluster)
  }

  private def embeddingTable(vocabSize: Int, random: Random): LookupTensorStateTemplate[GloveFactor] = {
    val values = Vector.fill(vocabSize * embeddingDim)((random.nextDouble() - 0.5) / math.sqrt(embeddingDim))
    val tensor = Backend.tensorDouble(values, Seq(vocabSize, embeddingDim))
    LookupTensorStateTemplate.fromTensor[GloveFactor](tensor, Seq(embeddingDim))
  }

  private def cooccurrences(sentences: Seq[Vector[Int]]): Vector[Cooccurrence] = {
    val counts = mutable.Map.empty[(Int, Int), Double]
    sentences.foreach { sentence =>
      for {
        i <- sentence.indices
        j <- (i + 1) until math.min(i + windowSize + 1, sentence.size)
      } {
        val forward = (sentence(i), sentence(j))
        val backward = forward.swap
        val weight = 1.0 / (j - i)
        counts.update(forward, counts.getOrElse(forward, 0.0) + weight)
        counts.update(backward, counts.getOrElse(backward, 0.0) + weight)
      }
    }
    counts.toVector.sortBy(_._1).map { case ((word, context), count) => Cooccurrence(word, context, count) }
  }
}
