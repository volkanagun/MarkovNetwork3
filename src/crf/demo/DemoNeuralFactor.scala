package crf.demo

import crf.factor.*
import crf.inference.MeanField
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoNeuralFactor {

  private final case class RegressionExample(token1: Int, token2: Int, target: Tensor)
  private final case class ClassificationExample(token1: Int, token2: Int, label: Int, auxLabel: Int)

  def main(args: Array[String]): Unit = {
    runTensorRegressionDemo()
    runDiscreteClassificationDemo()
  }

  private def runTensorRegressionDemo(): Unit = {
    val random = new Random(11L)
    val vocabSize = 6
    val embeddingDim = 4
    val outputDim = 3
    val trainSize = 64
    val testSize = 24

    val tokenEmbeddings = Parameters.fromTensor(
      Backend.tensorDouble(
        Seq(
           0.9,  0.1,  0.0,  0.4,
           0.7, -0.1,  0.3,  0.2,
           0.1,  0.8, -0.4,  0.6,
          -0.2,  0.5,  0.9, -0.3,
           0.4, -0.6,  0.7,  0.1,
           0.3,  0.2, -0.5,  0.8
        ),
        Seq(vocabSize, embeddingDim)
      )
    )
    val neuralWeight = Parameters.randn(Seq(embeddingDim * 2, outputDim), scale = 0.15)
    val neuralBias = Parameters.fromTensor(Backend.zeros(Seq(outputDim)))

    val sharedModel = new FactorGraphModel
    Seq(tokenEmbeddings, neuralWeight, neuralBias).foreach(sharedModel.addParameter)

    val trainData = Vector.fill(trainSize)(sampleRegressionExample(random, tokenEmbeddings, outputDim))
    val testData = Vector.fill(testSize)(sampleRegressionExample(random, tokenEmbeddings, outputDim))

    val trainer = new LBFGSNeuralTrainer(maxIterations = 25, initialStepSize = 0.8)
    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      buildRegressionExample(
        example = example,
        exampleId = idx.toLong,
        tokenEmbeddings = tokenEmbeddings,
        neuralWeight = neuralWeight,
        neuralBias = neuralBias
      )
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val testLoss = testData.zipWithIndex.map { case (example, idx) =>
      val (model, _, outputVar) = buildRegressionModel(
        example = example,
        exampleId = 10_000L + idx,
        tokenEmbeddings = tokenEmbeddings,
        neuralWeight = neuralWeight,
        neuralBias = neuralBias
      )
      val factor = model.factors.collectFirst { case neural: NeuralFactor => neural }.get
      Backend.itemDouble(factor.supervisedLoss(example.target))
    }.sum / testData.size.toDouble

    println(s"Neural tensor backend: ${report.backend}")
    println(f"Neural tensor loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f")
    println(f"Neural tensor test MSE: $testLoss%.4f")
  }

  private def runDiscreteClassificationDemo(): Unit = {
    val random = new Random(17L)
    val numLabels = 3
    val vocabSize = 8
    val embeddingDim = 5
    val trainSize = 12
    val testSize = 6

    val tokenEmbeddings = Parameters.randn(Seq(vocabSize, embeddingDim), scale = 0.2)
    val neuralWeight = Parameters.randn(Seq(embeddingDim * 2, numLabels), scale = 0.2)
    val neuralBias = Parameters.fromTensor(Backend.zeros(Seq(numLabels)))
    val auxProjection = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val pairTable = Parameters.fromTensor(
      Backend.tensorDouble(
        Seq(
           1.4, -0.8, -0.8,
          -0.8,  1.4, -0.8,
          -0.8, -0.8,  1.4
        ),
        Seq(numLabels, numLabels)
      )
    )

    val sharedModel = new FactorGraphModel
    Seq(tokenEmbeddings, neuralWeight, neuralBias, auxProjection, pairTable).foreach(sharedModel.addParameter)

    val trainData = Vector.fill(trainSize)(sampleClassificationExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleClassificationExample(random, numLabels))

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new MeanField(maxIterations = 4, damping = 0.2, tolerance = 1e-5),
      maxIterations = 4,
      initialStepSize = 0.7
    )

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      val (model, y, aux) = buildClassificationModel(
        example = example,
        exampleId = idx.toLong,
        tokenEmbeddings = tokenEmbeddings,
        neuralWeight = neuralWeight,
        neuralBias = neuralBias,
        auxProjection = auxProjection,
        pairTable = pairTable,
        embeddingDim = embeddingDim,
        numLabels = numLabels
      )
      SupervisedMeanFieldExample(model, Map(y -> example.label, aux -> example.auxLabel))
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new MeanField(maxIterations = 5, damping = 0.15, tolerance = 1e-5)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val (model, y, aux) = buildClassificationModel(
        example = example,
        exampleId = 20_000L + idx,
        tokenEmbeddings = tokenEmbeddings,
        neuralWeight = neuralWeight,
        neuralBias = neuralBias,
        auxProjection = auxProjection,
        pairTable = pairTable,
        embeddingDim = embeddingDim,
        numLabels = numLabels
      )

      val beliefs = inference.run(model).marginals
      val predictedY = Backend.itemLong(Backend.argmax(beliefs(y), axis = 0)).toInt
      val predictedAux = Backend.itemLong(Backend.argmax(beliefs(aux), axis = 0)).toInt
      val correct = Seq(predictedY == example.label, predictedAux == example.auxLabel).count(identity)
      correct / 2.0
    }.sum / testData.size.toDouble

    println(s"Neural discrete backend: ${report.backend}")
    println(f"Neural discrete loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f")
    println(f"Neural discrete mean accuracy: ${accuracy * 100.0}%.2f%%")
  }

  private def sampleRegressionExample(
                                       random: Random,
                                       tokenEmbeddings: ParameterTensor,
                                       outputDim: Int
                                     ): RegressionExample = {
    val token1 = random.nextInt(6)
    val token2 = random.nextInt(6)
    val embedding1 = lookupEmbedding(tokenEmbeddings, token1)
    val embedding2 = lookupEmbedding(tokenEmbeddings, token2)

    val target = Backend.tensorDouble(
      Seq(
        at(embedding1, 0) + 0.5 * at(embedding2, 1),
        at(embedding1, 2) - at(embedding2, 3),
        0.25 * (token1 - token2).toDouble
      ).take(outputDim),
      Seq(outputDim)
    )

    RegressionExample(token1, token2, target)
  }

  private def sampleClassificationExample(random: Random, numLabels: Int): ClassificationExample = {
    val token1 = random.nextInt(8)
    val token2 = random.nextInt(8)
    val label = token1 % numLabels
    val auxLabel = label
    ClassificationExample(token1, token2, label, auxLabel)
  }

  private def buildRegressionExample(
                                      example: RegressionExample,
                                      exampleId: Long,
                                      tokenEmbeddings: ParameterTensor,
                                      neuralWeight: ParameterTensor,
                                      neuralBias: ParameterTensor
                                    ): SupervisedNeuralExample = {
    val (model, _, outputVar) = buildRegressionModel(
      example,
      exampleId,
      tokenEmbeddings,
      neuralWeight,
      neuralBias
    )

    SupervisedNeuralExample(
      model = model,
      tensorTargets = Map(outputVar -> example.target)
    )
  }

  private def buildRegressionModel(
                                    example: RegressionExample,
                                    exampleId: Long,
                                    tokenEmbeddings: ParameterTensor,
                                    neuralWeight: ParameterTensor,
                                    neuralBias: ParameterTensor
                                  ): (FactorGraphModel, NeuralFactor, ObservedTensorVar) = {
    val model = new FactorGraphModel
    val tensorDomain = TensorDomain(Seq(tokenEmbeddings.value.shape(1)))

    val e1 = LookupVar(exampleId * 10 + 1, example.token1, tokenEmbeddings, tensorDomain)
    val e2 = LookupVar(exampleId * 10 + 2, example.token2, tokenEmbeddings, tensorDomain)
    val outputVar = ObservedTensorVar(exampleId * 10 + 3, Backend.zeros(example.target.shape), TensorDomain(example.target.shape))
    val neuralFactor = new NeuralFactor(
      inputVariables = Seq(e1, e2),
      outputVariable = outputVar,
      weight = neuralWeight,
      bias = neuralBias,
      outputMode = NeuralOutputMode.TensorOutput(example.target.shape)
    )

    Seq(e1, e2, outputVar).foreach(model.addVariable)
    model.addFactor(neuralFactor)

    (model, neuralFactor, outputVar)
  }

  private def buildClassificationModel(
                                        example: ClassificationExample,
                                        exampleId: Long,
                                        tokenEmbeddings: ParameterTensor,
                                        neuralWeight: ParameterTensor,
                                        neuralBias: ParameterTensor,
                                        auxProjection: ParameterTensor,
                                        pairTable: ParameterTensor,
                                        embeddingDim: Int,
                                        numLabels: Int
                                      ): (FactorGraphModel, DiscreteVar, DiscreteVar) = {
    val model = new FactorGraphModel
    val tensorDomain = TensorDomain(Seq(embeddingDim))

    val y = DiscreteIndexVar(exampleId * 10 + 1, IndexDomain(numLabels))
    val aux = DiscreteIndexVar(exampleId * 10 + 2, IndexDomain(numLabels))
    val e1 = LookupVar(exampleId * 10 + 3, example.token1, tokenEmbeddings, tensorDomain)
    val e2 = LookupVar(exampleId * 10 + 4, example.token2, tokenEmbeddings, tensorDomain)
    val auxEmbedding = LookupVar(exampleId * 10 + 5, example.token2, tokenEmbeddings, tensorDomain)

    Seq(y, aux, e1, e2, auxEmbedding).foreach(model.addVariable)

    model.addFactor(
      new NeuralFactor(
        inputVariables = Seq(e1, e2),
        outputVariable = y,
        weight = neuralWeight,
        bias = neuralBias,
        outputMode = NeuralOutputMode.DiscreteOutput(numLabels)
      )
    )
    model.addFactor(new LabelEmbeddingFactor(aux, auxEmbedding, auxProjection))
    model.addFactor(new DenseTableFactor(Seq(y, aux), pairTable))

    (model, y, aux)
  }

  private def lookupEmbedding(table: ParameterTensor, index: Int): Tensor =
    Backend.squeeze(
      Backend.indexSelect(table.value, axis = 0, index = Backend.tensorLong(Seq(index), Seq(1))),
      axis = 0
    )

  private def at(tensor: Tensor, index: Int): Double =
    Backend.toDoubleSeq(tensor)(index)
}
