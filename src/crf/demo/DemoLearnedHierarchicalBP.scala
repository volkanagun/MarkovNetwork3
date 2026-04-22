package crf.demo

import crf.factor.*
import crf.inference.LoopyBP
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoLearnedHierarchicalBP {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int], hidden: Int)

  def main(args: Array[String]): Unit = {
    val random = new Random(23L)

    val numLabels = 3
    val hiddenStates = 4
    val vocabSize = 9
    val embeddingDim = 8
    val trainSize = 30
    val testSize = 10

    val tokenEmbeddings = Parameters.randn(Seq(vocabSize, embeddingDim), scale = 0.25)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val leftToHidden = Parameters.randn(Seq(embeddingDim, numLabels, hiddenStates), scale = 0.15)
    val rightToHidden = Parameters.randn(Seq(embeddingDim, numLabels, hiddenStates), scale = 0.15)
    val hiddenToThird = Parameters.randn(Seq(embeddingDim, hiddenStates, numLabels), scale = 0.15)

    val sharedModel = new FactorGraphModel
    Seq(tokenEmbeddings, unary1, unary2, unary3, leftToHidden, rightToHidden, hiddenToThird)
      .foreach(sharedModel.addParameter)

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels, hiddenStates))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels, hiddenStates))

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      val (model, labels) = buildModel(
        example,
        idx.toLong,
        tokenEmbeddings,
        unary1,
        unary2,
        unary3,
        leftToHidden,
        rightToHidden,
        hiddenToThird,
        embeddingDim,
        numLabels,
        hiddenStates
      )
      SupervisedBPExample(model, labels.zip(example.labels).toMap)
    }

    val trainer = new LBFGSBPTrainer(
      inferenceFactory = () => new LoopyBP(maxIterations = 10),
      maxIterations = 10,
      initialStepSize = 0.7
    )
    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new LoopyBP(maxIterations = 12)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val (model, labels) = buildModel(
        example,
        10000L + idx,
        tokenEmbeddings,
        unary1,
        unary2,
        unary3,
        leftToHidden,
        rightToHidden,
        hiddenToThird,
        embeddingDim,
        numLabels,
        hiddenStates
      )
      val beliefs = inference.run(model).marginals
      val predicted = labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / testData.size

    println(s"Backend: ${report.backend}")
    println(f"Learned loopy-BP loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f evals=${report.losses.size}")
    println(f"Learned loopy-BP accuracy: ${accuracy * 100.0}%.2f%%")
  }

  private def sampleExample(random: Random, numLabels: Int, hiddenStates: Int): SyntheticExample = {
    val hidden = random.nextInt(hiddenStates)
    val y1 = hidden % numLabels
    val y2 = (hidden + 1) % numLabels
    val y3 = (y1 + y2) % numLabels

    val token1 = y1 + numLabels * random.nextInt(3)
    val token2 = y2 + numLabels * random.nextInt(3)
    val token3 = y3 + numLabels * random.nextInt(3)

    SyntheticExample(Seq(token1, token2, token3), Seq(y1, y2, y3), hidden)
  }

  private def buildModel(
                          example: SyntheticExample,
                          exampleId: Long,
                          tokenEmbeddings: ParameterTensor,
                          unary1: ParameterTensor,
                          unary2: ParameterTensor,
                          unary3: ParameterTensor,
                          leftToHidden: ParameterTensor,
                          rightToHidden: ParameterTensor,
                          hiddenToThird: ParameterTensor,
                          embeddingDim: Int,
                          numLabels: Int,
                          hiddenStates: Int
                        ): (FactorGraphModel, Seq[DiscreteVar]) = {
    val model = new FactorGraphModel

    val y1 = discreteVar(exampleId * 10 + 1, numLabels)
    val y2 = discreteVar(exampleId * 10 + 2, numLabels)
    val y3 = discreteVar(exampleId * 10 + 3, numLabels)
    val h12 = discreteVar(exampleId * 10 + 4, hiddenStates)

    val tensorDomain = TensorDomain(Seq(embeddingDim))
    val e1 = LookupVar(exampleId * 10 + 5, example.tokens(0), tokenEmbeddings, tensorDomain)
    val e2 = LookupVar(exampleId * 10 + 6, example.tokens(1), tokenEmbeddings, tensorDomain)
    val e3 = LookupVar(exampleId * 10 + 7, example.tokens(2), tokenEmbeddings, tensorDomain)

    Seq(y1, y2, y3, h12).foreach(model.addVariable)

    model.addFactor(new UnaryEmbeddingBPFactor(y1, e1, unary1))
    model.addFactor(new UnaryEmbeddingBPFactor(y2, e2, unary2))
    model.addFactor(new UnaryEmbeddingBPFactor(y3, e3, unary3))
    model.addFactor(new EmbeddingPairwiseBPFactor(y1, h12, e1, leftToHidden))
    model.addFactor(new EmbeddingPairwiseBPFactor(y2, h12, e2, rightToHidden))
    model.addFactor(new EmbeddingPairwiseBPFactor(h12, y3, e3, hiddenToThird))

    (model, Seq(y1, y2, y3))
  }

  private def discreteVar(idValue: Long, size: Int): DiscreteVar =
    DiscreteIndexVar(idValue, IndexDomain(size))
}
