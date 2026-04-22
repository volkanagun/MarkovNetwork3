package crf.demo

import crf.factor.*
import crf.inference.MeanField
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoArbitraryCRF {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])

  def main(args: Array[String]): Unit = {
    val random = new Random(7L)

    val numLabels = 3
    val vocabSize = 6
    val embeddingDim = 8
    val trainSize = 400
    val testSize = 1000

    val tokenEmbeddings = Parameters.randn(Seq(vocabSize, embeddingDim), scale = 0.25)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.2)
    val triadic = Parameters.randn(Seq(numLabels, numLabels, numLabels), scale = 0.2)

    val sharedModel = new FactorGraphModel
    Seq(tokenEmbeddings, unary1, unary2, unary3, triadic).foreach(sharedModel.addParameter)

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new MeanField(maxIterations = 10, damping = 0.35, tolerance = 1e-5),
      maxIterations = 15,
      initialStepSize = 0.8
    )

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      toTrainingExample(
        example,
        exampleId = idx.toLong,
        tokenEmbeddings = tokenEmbeddings,
        unary1 = unary1,
        unary2 = unary2,
        unary3 = unary3,
        triadic = triadic,
        embeddingDim = embeddingDim,
        numLabels = numLabels
      )
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new MeanField(maxIterations = 12, damping = 0.2, tolerance = 1e-5)
    val testAccuracy = testData.zipWithIndex.map { case (example, idx) =>
      val instance = buildModel(
        example,
        exampleId = 10_000L + idx,
        tokenEmbeddings = tokenEmbeddings,
        unary1 = unary1,
        unary2 = unary2,
        unary3 = unary3,
        triadic = triadic,
        embeddingDim = embeddingDim,
        numLabels = numLabels
      )
      val beliefs = inference.run(instance._1).marginals
      val predictions = instance._2.map(variable => Backend.itemLong(Backend.argmax(beliefs(variable), axis = 0)).toInt)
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

  private def toTrainingExample(
                                 example: SyntheticExample,
                                 exampleId: Long,
                                 tokenEmbeddings: ParameterTensor,
                                 unary1: ParameterTensor,
                                 unary2: ParameterTensor,
                                 unary3: ParameterTensor,
                                 triadic: ParameterTensor,
                                 embeddingDim: Int,
                                 numLabels: Int
                               ): SupervisedMeanFieldExample = {
    val (model, labels) = buildModel(
      example,
      exampleId,
      tokenEmbeddings,
      unary1,
      unary2,
      unary3,
      triadic,
      embeddingDim,
      numLabels
    )

    SupervisedMeanFieldExample(
      model = model,
      targets = labels.zip(example.labels).toMap
    )
  }

  private def buildModel(
                          example: SyntheticExample,
                          exampleId: Long,
                          tokenEmbeddings: ParameterTensor,
                          unary1: ParameterTensor,
                          unary2: ParameterTensor,
                          unary3: ParameterTensor,
                          triadic: ParameterTensor,
                          embeddingDim: Int,
                          numLabels: Int
                        ): (FactorGraphModel, Seq[DiscreteVar]) = {
    val model = new FactorGraphModel

    val y1 = DiscreteIndexVar(exampleId * 10 + 1, IndexDomain(numLabels))
    val y2 = DiscreteIndexVar(exampleId * 10 + 2, IndexDomain(numLabels))
    val y3 = DiscreteIndexVar(exampleId * 10 + 3, IndexDomain(numLabels))

    val tensorDomain = TensorDomain(Seq(embeddingDim))
    val e1 = LookupVar(exampleId * 10 + 4, example.tokens(0), tokenEmbeddings, tensorDomain)
    val e2 = LookupVar(exampleId * 10 + 5, example.tokens(1), tokenEmbeddings, tensorDomain)
    val e3 = LookupVar(exampleId * 10 + 6, example.tokens(2), tokenEmbeddings, tensorDomain)

    Seq(y1, y2, y3, e1, e2, e3).foreach(model.addVariable)
    model.addFactor(new LabelEmbeddingFactor(y1, e1, unary1))
    model.addFactor(new LabelEmbeddingFactor(y2, e2, unary2))
    model.addFactor(new LabelEmbeddingFactor(y3, e3, unary3))
    model.addFactor(new DenseTableFactor(Seq(y1, y2, y3), triadic))

    (model, Seq(y1, y2, y3))
  }
}
