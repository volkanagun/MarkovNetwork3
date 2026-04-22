package crf.demo

import crf.factor.*
import crf.inference.LoopyBP
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoMixedSemiSupervisedBP {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])

  def main(args: Array[String]): Unit = {
    val random = new Random(29L)

    val numLabels = 3
    val vocabSize = 9
    val embeddingDim = 8
    val trainSize = 24
    val testSize = 8

    val tokenEmbeddings = Parameters.randn(Seq(vocabSize, embeddingDim), scale = 0.25)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val pair12 = Parameters.randn(Seq(numLabels, numLabels), scale = 0.1)
    val pair23 = Parameters.randn(Seq(numLabels, numLabels), scale = 0.1)
    val triadic = Parameters.randn(Seq(numLabels, numLabels, numLabels), scale = 0.08)

    val sharedModel = new FactorGraphModel
    Seq(tokenEmbeddings, unary1, unary2, unary3, pair12, pair23, triadic).foreach(sharedModel.addParameter)

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    val semiSupervised = trainData.zipWithIndex.map { case (example, idx) =>
      val (model, labels) = buildModel(
        example,
        idx.toLong,
        tokenEmbeddings,
        unary1,
        unary2,
        unary3,
        pair12,
        pair23,
        triadic,
        embeddingDim,
        numLabels
      )
      SemiSupervisedBPExample(
        model = model,
        labeledTargets = Map(labels(0) -> example.labels(0), labels(1) -> example.labels(1)),
        unlabeledVariables = Seq(labels(2))
      )
    }

    val trainer = new SampleRank(
      inferenceFactory = () => new LoopyBP(maxIterations = 10),
      epochs = 8,
      stepSize = 0.05,
      confidenceThreshold = 0.55,
      unlabeledWeight = 0.25
    )
    val report = trainer.trainExamples(sharedModel, semiSupervised)

    val inference = new LoopyBP(maxIterations = 12)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val (model, labels) = buildModel(
        example,
        10000L + idx,
        tokenEmbeddings,
        unary1,
        unary2,
        unary3,
        pair12,
        pair23,
        triadic,
        embeddingDim,
        numLabels
      )
      val beliefs = inference.run(model).marginals
      val predicted = labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / testData.size

    println(s"Backend: ${report.backend}")
    println(f"Mixed semi-supervised SampleRank loss: first=${report.losses.headOption.getOrElse(0.0)}%.4f last=${report.losses.lastOption.getOrElse(0.0)}%.4f updates=${report.losses.size}")
    println(f"Mixed-factor loopy-BP accuracy: ${accuracy * 100.0}%.2f%%")
    println("Model mixes BP pairwise factors with mean-field unary and triadic factors in the same graph.")
  }

  private def sampleExample(random: Random, numLabels: Int): SyntheticExample = {
    val y1 = random.nextInt(numLabels)
    val y2 = (y1 + random.nextInt(numLabels)) % numLabels
    val y3 = (y1 + y2) % numLabels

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
                          pair12: ParameterTensor,
                          pair23: ParameterTensor,
                          triadic: ParameterTensor,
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
    model.addFactor(new PairwiseBPFactor(y1, y2, pair12.value))
    model.addFactor(new PairwiseBPFactor(y2, y3, pair23.value))
    model.addFactor(new DenseTableFactor(Seq(y1, y2, y3), triadic))

    (model, Seq(y1, y2, y3))
  }

  private def discreteVar(idValue: Long, size: Int): DiscreteVar =
    DiscreteIndexVar(idValue, IndexDomain(size))
}
