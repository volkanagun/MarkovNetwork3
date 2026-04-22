package crf.demo

import crf.factor.*
import crf.inference.MeanField
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoHierarchicalMeanFieldCRF {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])

  def main(args: Array[String]): Unit = {
    val random = new Random(11L)

    val numLabels = 3
    val vocabSize = 9
    val embeddingDim = 10
    val hiddenRank = 6
    val trainSize = 24
    val testSize = 8

    val tokenEmbeddings = Parameters.randn(Seq(vocabSize, embeddingDim), scale = 0.2)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val leftProjection = Parameters.randn(Seq(embeddingDim, hiddenRank, numLabels), scale = 0.1)
    val rightProjection = Parameters.randn(Seq(embeddingDim, hiddenRank, numLabels), scale = 0.1)
    val thirdProjection = Parameters.randn(Seq(embeddingDim, hiddenRank, numLabels), scale = 0.1)

    val sharedModel = new FactorGraphModel
    Seq(tokenEmbeddings, unary1, unary2, unary3, leftProjection, rightProjection, thirdProjection)
      .foreach(sharedModel.addParameter)

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new MeanField(maxIterations = 8, damping = 0.3, tolerance = 1e-5),
      maxIterations = 8,
      initialStepSize = 0.6
    )

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      val (model, labels) = buildModel(
        example,
        idx.toLong,
        tokenEmbeddings,
        unary1,
        unary2,
        unary3,
        leftProjection,
        rightProjection,
        thirdProjection,
        embeddingDim,
        numLabels
      )
      SupervisedMeanFieldExample(model, labels.zip(example.labels).toMap)
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new MeanField(maxIterations = 10, damping = 0.2, tolerance = 1e-5)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val (model, labels) = buildModel(
        example,
        10000L + idx,
        tokenEmbeddings,
        unary1,
        unary2,
        unary3,
        leftProjection,
        rightProjection,
        thirdProjection,
        embeddingDim,
        numLabels
      )
      val beliefs = inference.run(model).marginals
      val predicted = labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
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

  private def buildModel(
                          example: SyntheticExample,
                          exampleId: Long,
                          tokenEmbeddings: ParameterTensor,
                          unary1: ParameterTensor,
                          unary2: ParameterTensor,
                          unary3: ParameterTensor,
                          leftProjection: ParameterTensor,
                          rightProjection: ParameterTensor,
                          thirdProjection: ParameterTensor,
                          embeddingDim: Int,
                          numLabels: Int
                        ): (FactorGraphModel, Seq[DiscreteVar]) = {
    val model = new FactorGraphModel

    val y1 = discreteVar(exampleId * 10 + 1, numLabels)
    val y2 = discreteVar(exampleId * 10 + 2, numLabels)
    val y3 = discreteVar(exampleId * 10 + 3, numLabels)

    val tensorDomain = TensorDomain(Seq(embeddingDim))
    val e1 = LookupVar(exampleId * 10 + 4, example.tokens(0), tokenEmbeddings, tensorDomain)
    val e2 = LookupVar(exampleId * 10 + 5, example.tokens(1), tokenEmbeddings, tensorDomain)
    val e3 = LookupVar(exampleId * 10 + 6, example.tokens(2), tokenEmbeddings, tensorDomain)

    Seq(y1, y2, y3, e1, e2, e3).foreach(model.addVariable)

    model.addFactor(new LabelEmbeddingFactor(y1, e1, unary1))
    model.addFactor(new LabelEmbeddingFactor(y2, e2, unary2))
    model.addFactor(new LabelEmbeddingFactor(y3, e3, unary3))
    model.addFactor(
      new HierarchicalTensorFactor(
        y1,
        y2,
        y3,
        e1,
        e2,
        e3,
        leftProjection,
        rightProjection,
        thirdProjection
      )
    )

    (model, Seq(y1, y2, y3))
  }

  private def discreteVar(idValue: Long, numLabels: Int): DiscreteVar =
    DiscreteIndexVar(idValue, IndexDomain(numLabels))
}
