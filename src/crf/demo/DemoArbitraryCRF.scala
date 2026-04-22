package crf.demo

import crf.factor.*
import crf.inference.MeanField
import crf.model.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoArbitraryCRF {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])
  private final case class Outputs(labels: Seq[DiscreteVar], embeddings: Seq[LookupVar])

  def main(args: Array[String]): Unit = {
    val random = new Random(7L)

    val numLabels = 3
    val vocabSize = 6
    val embeddingDim = 8
    val trainSize = 1024
    val testSize = 256

    val template = modelTemplate(
      vocabSize = vocabSize,
      embeddingDim = embeddingDim,
      numLabels = numLabels
    )
    val sharedModel = template.sharedModel

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new MeanField(maxIterations = 10, damping = 0.35, tolerance = 1e-5),
      maxIterations = 15,
      initialStepSize = 0.8,
      batchSize = 256,
      batchSeed = 7L,
      logger = TrainingLogger.fromVerbose(true)
    )

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      template.supervisedInferenceExampleWithId(example, idx.toLong) { (currentExample, outputs) =>
        outputs.labels.zip(currentExample.labels).toMap
      }
    }
    
    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new MeanField(maxIterations = 12, damping = 0.2, tolerance = 1e-5)
    val testAccuracy = testData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 10_000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predictions = instance.outputs.labels.map(variable => Backend.itemLong(Backend.argmax(beliefs(variable), axis = 0)).toInt)
      predictions.zip(example.labels).count { case (predicted, gold) => predicted == gold } / example.labels.size.toDouble
    }.sum / testData.size

    println(s"Backend: ${report.backend}")
    println(f"LBFGS loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f evals=${report.losses.size}")
    println(f"Test label accuracy: ${testAccuracy * 100.0}%.2f%%")
    println(s"Sample training example: tokens=${trainData.head.tokens.mkString("[", ", ", "]")} labels=${trainData.head.labels.mkString("[", ", ", "]")}")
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
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val triadic = Parameters.randn(Seq(numLabels, numLabels, numLabels), scale = 0.2)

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
