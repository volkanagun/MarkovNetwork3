package crf.demo

import crf.factor.*
import crf.inference.MeanField
import crf.model.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoHierarchicalMeanFieldCRF {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])
  private final case class Outputs(labels: Seq[DiscreteVar], embeddings: Seq[LookupVar])

  def main(args: Array[String]): Unit = {
    val random = new Random(11L)

    val numLabels = 3
    val vocabSize = 9
    val embeddingDim = 10
    val hiddenRank = 6
    val trainSize = 24
    val testSize = 8

    val template = modelTemplate(
      vocabSize = vocabSize,
      embeddingDim = embeddingDim,
      numLabels = numLabels,
      hiddenRank = hiddenRank
    )
    val sharedModel = template.sharedModel

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new MeanField(maxIterations = 8, damping = 0.3, tolerance = 1e-5),
      maxIterations = 8,
      initialStepSize = 0.6
    )

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      template.supervisedInferenceExampleWithId(example, idx.toLong) { (currentExample, outputs) =>
        outputs.labels.zip(currentExample.labels).toMap
      }
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new MeanField(maxIterations = 10, damping = 0.2, tolerance = 1e-5)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 10000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predicted = instance.outputs.labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / testData.size

    println(s"Backend: ${report.backend}")
    println(f"Hierarchical mean-field loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f evals=${report.losses.size}")
    println(f"Hierarchical mean-field accuracy: ${accuracy * 100.0}%.2f%%")
    println(
      "Interaction design: unary LabelEmbeddingFactors provide local scores, " +
        "HierarchicalTensorFactor composes parameter spaces from y1/y2 first and then couples them to y3."
    )
  }

  private def sampleExample(random: Random, numLabels: Int): SyntheticExample = {
    val y1 = random.nextInt(numLabels)
    val y2 = random.nextInt(numLabels)
    val y3 = (2 * y1 + y2) % numLabels

    val token1 = y1 + numLabels * random.nextInt(3)
    val token2 = y2 + numLabels * random.nextInt(3)
    val token3 = y3 + numLabels * random.nextInt(3)

    SyntheticExample(Seq(token1, token2, token3), Seq(y1, y2, y3))
  }

  private def modelTemplate(
                             vocabSize: Int,
                             embeddingDim: Int,
                             numLabels: Int,
                             hiddenRank: Int
                           ): ModelTemplate[SyntheticExample, Outputs] = {
    val tokenEmbeddings =
      LookupTensorStateTemplate.randn[Outputs](vocabSize, Seq(embeddingDim), scale = 0.2)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val leftProjection = Parameters.randn(Seq(embeddingDim, hiddenRank, numLabels), scale = 0.1)
    val rightProjection = Parameters.randn(Seq(embeddingDim, hiddenRank, numLabels), scale = 0.1)
    val thirdProjection = Parameters.randn(Seq(embeddingDim, hiddenRank, numLabels), scale = 0.1)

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
      new SingleHierarchicalTensorFactorTemplate(
        labels = _.labels,
        embeddings = _.embeddings,
        leftProjection = leftProjection,
        rightProjection = rightProjection,
        thirdProjection = thirdProjection
      )
    )
  }
}
