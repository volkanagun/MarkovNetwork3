package crf.demo

import crf.distributed.*
import crf.model.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoDistributedArbitraryCRF {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])
  private final case class Outputs(labels: Seq[DiscreteVar], embeddings: Seq[LookupVar])

  def main(args: Array[String]): Unit = {
    val random = new Random(13L)

    val numLabels = 3
    val vocabSize = 6
    val embeddingDim = 8
    val trainSize = args.headOption.map(_.toInt).getOrElse(102400)

    val template = modelTemplate(
      vocabSize = vocabSize,
      embeddingDim = embeddingDim,
      numLabels = numLabels
    )
    val distributedSettings =
      DistributedExecutionSettings(
        distributionModel =
          OverheadAwareDistributionModel(
            minItemsForIgnite = 128,
            minExpectedRunsForIgnite = 2,
            localHeapBudgetBytes = 64L * 1024L * 1024L
          ),
        cluster = IgniteClusterSettings.client(
          addresses = Seq("192.168.0.105:10800"),
          clientName = "crf-demo-distributed-client",
          deploymentUnitId = "markovnetwork3-distributed",
          deploymentVersion = "1.0.0"
        ),
        preferSharedMemory = true,
        forceIgnite = true
      )
    val distributedTemplate = new DistributedModelTemplate(template, distributedSettings)

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val prepared = distributedTemplate.prepareSupervisedInferenceWorkload(
      trainData,
      expectedRuns = 64
    ) { (example, outputs) =>
      outputs.labels.zip(example.labels).toMap
    }

    val trainer = new DistributedLBFGSTrainer(
      DistributedLBFGSTrainerSettings(
        inference = DistributedInferenceSettings.MeanFieldSettings(
          maxIterations = 10,
          damping = 0.35,
          tolerance = 1e-50
        ),
        distributed = distributedSettings,
        maxIterations = 12,
        initialStepSize = 0.8,
        tolerance = 1e-50,
        batchSize = 256,
        parallelBatchSize = 1024,
        batchSeed = 13L,

        logger = TrainingLogger.fromVerbose(true)
      )
    )

    try {
      val report = trainer.trainPrepared(template.sharedModel, prepared)
      println(s"Distributed mode: ${prepared.executionMode}")
      println(s"Decision: ${prepared.decisionReason}")
      println(s"Backend: ${report.backend}")
      println(f"LBFGS loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f evals=${report.losses.size}")
    } finally {
      prepared.close()
      IgniteDistributedRuntime.shutdown(distributedSettings.cluster)
    }
  }

  private def sampleExample(random: Random, numLabels: Int): SyntheticExample = {
    val y1 = random.nextInt(numLabels)
    val y2 = random.nextInt(numLabels)
    val y3 = (y1 + y2) % numLabels

    val token1 = y1 + numLabels * random.nextInt(2)
    val token2 = ((y2 + 1) % numLabels) + numLabels * random.nextInt(2)
    val token3 = y3 + numLabels * random.nextInt(2)

    SyntheticExample(
      tokens = Seq(token1, token2, token3),
      labels = Seq(y1, y2, y3)
    )
  }

  private def modelTemplate(
                             vocabSize: Int,
                             embeddingDim: Int,
                             numLabels: Int
                           ): ModelTemplate[SyntheticExample, Outputs] = {
    val tokenEmbeddings =
      LookupTensorStateTemplate.randn[Outputs](vocabSize, Seq(embeddingDim), scale = 0.25)
    val unary1 = crf.tensor.Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val unary2 = crf.tensor.Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val unary3 = crf.tensor.Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val triadic = crf.tensor.Parameters.randn(Seq(numLabels, numLabels, numLabels), scale = 0.2)

    new ModelTemplate[SyntheticExample, Outputs]()({ builder =>
      Outputs(
        labels = builder.discreteSeq(3, numLabels),
        embeddings = builder.lookupSeq(builder.example.tokens, tokenEmbeddings)
      )
    }).withSubtemplates(
      tokenEmbeddings,
      new AlignedLabelEmbeddingFactorTemplate(
        labels = _.labels,
        embeddings = _.embeddings,
        projections = Seq(unary1, unary2, unary3)
      ),
      new SingleDenseTableFactorTemplate(
        variables = _.labels,
        table = triadic
      )
    )
  }
}
