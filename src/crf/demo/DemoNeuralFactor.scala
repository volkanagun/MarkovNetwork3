package crf.demo

import crf.factor.*
import crf.inference.MeanField
import crf.model.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoNeuralFactor {

  private final case class RegressionExample(token1: Int, token2: Int, target: Tensor)
  private final case class ClassificationExample(token1: Int, token2: Int, label: Int, auxLabel: Int)

  private final case class RegressionOutputs(inputs: Seq[LookupVar], output: ObservedTensorVar)
  private final case class ClassificationOutputs(
                                                  y: DiscreteVar,
                                                  aux: DiscreteVar,
                                                  inputs: Seq[LookupVar],
                                                  auxEmbedding: LookupVar
                                                )

  def main(args: Array[String]): Unit = {
    runTensorRegressionDemo()
    runDiscreteClassificationDemo()
  }

  private def runTensorRegressionDemo(): Unit = {
    val random = new Random(11L)
    val vocabSize = 6
    val embeddingDim = 4
    val outputDim = 3
    val trainSize = 512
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
    val template = regressionTemplate(tokenEmbeddings, neuralWeight, embeddingDim, outputDim)
    val sharedModel = template.sharedModel

    val trainData = Vector.fill(trainSize)(sampleRegressionExample(random, tokenEmbeddings, outputDim))
    val testData = Vector.fill(testSize)(sampleRegressionExample(random, tokenEmbeddings, outputDim))

    val trainer = new LBFGSTrainer(maxIterations = 25, initialStepSize = 0.8)
    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, idx.toLong)
      SupervisedNeuralExample(
        model = instance.model,
        tensorTargets = Map(instance.outputs.output -> example.target)
      )
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val testLoss = testData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 10_000L + idx)
      val factor = instance.model.factors.collectFirst { case neural: NeuralFactor => neural }.get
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
    val trainSize = 512
    val testSize = 64

    val tokenEmbeddings = Parameters.randn(Seq(vocabSize, embeddingDim), scale = 0.2)
    val neuralWeight = Parameters.randn(Seq(embeddingDim * 2, numLabels), scale = 0.2)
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

    val template = classificationTemplate(
      tokenEmbeddings = tokenEmbeddings,
      neuralWeight = neuralWeight,
      auxProjection = auxProjection,
      pairTable = pairTable,
      embeddingDim = embeddingDim,
      numLabels = numLabels
    )
    val sharedModel = template.sharedModel

    val trainData = Vector.fill(trainSize)(sampleClassificationExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleClassificationExample(random, numLabels))

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new MeanField(maxIterations = 4, damping = 0.2, tolerance = 1e-5),
      maxIterations = 4,
      initialStepSize = 0.7
    )

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      template.supervisedInferenceExampleWithId(example, idx.toLong) { (currentExample, outputs) =>
        Map(outputs.y -> currentExample.label, outputs.aux -> currentExample.auxLabel)
      }
    }

    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new MeanField(maxIterations = 5, damping = 0.15, tolerance = 1e-5)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 20_000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predictedY = Backend.itemLong(Backend.argmax(beliefs(instance.outputs.y), axis = 0)).toInt
      val predictedAux = Backend.itemLong(Backend.argmax(beliefs(instance.outputs.aux), axis = 0)).toInt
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

  private def regressionTemplate(
                                  tokenEmbeddings: ParameterTensor,
                                  neuralWeight: ParameterTensor,
                                  embeddingDim: Int,
                                  outputDim: Int
                                ): ModelTemplate[RegressionExample, RegressionOutputs] = {
    val tokenState =
      new LookupTensorStateTemplate[RegressionOutputs](tokenEmbeddings, TensorDomain(Seq(embeddingDim)))

    new ModelTemplate[RegressionExample, RegressionOutputs]()({ builder =>
      RegressionOutputs(
        inputs = builder.lookupSeq(Seq(builder.example.token1, builder.example.token2), tokenState),
        output = builder.observedTensor(Backend.zeros(Seq(outputDim)), TensorDomain(Seq(outputDim)))
      )
    }).withSubtemplates(
      tokenState,
      new SingleNeuralFactorTemplate(
        inputs = _.inputs,
        output = _.output,
        weight = neuralWeight,
        mode = NeuralOutputMode.TensorOutput(Seq(outputDim))
      )
    )
  }

  private def classificationTemplate(
                                      tokenEmbeddings: ParameterTensor,
                                      neuralWeight: ParameterTensor,
                                      auxProjection: ParameterTensor,
                                      pairTable: ParameterTensor,
                                      embeddingDim: Int,
                                      numLabels: Int
                                    ): ModelTemplate[ClassificationExample, ClassificationOutputs] = {
    val tokenState =
      new LookupTensorStateTemplate[ClassificationOutputs](tokenEmbeddings, TensorDomain(Seq(embeddingDim)))

    new ModelTemplate[ClassificationExample, ClassificationOutputs]()({ builder =>
      ClassificationOutputs(
        y = builder.discrete(numLabels),
        aux = builder.discrete(numLabels),
        inputs = builder.lookupSeq(Seq(builder.example.token1, builder.example.token2), tokenState),
        auxEmbedding = builder.lookup(builder.example.token2, tokenState)
      )
    }).withSubtemplates(
      tokenState,
      new SingleNeuralFactorTemplate(
        inputs = _.inputs,
        output = _.y,
        weight = neuralWeight,
        mode = NeuralOutputMode.DiscreteOutput(numLabels)
      ),
      new AlignedLabelEmbeddingFactorTemplate(
        labels = outputs => Seq(outputs.aux),
        embeddings = outputs => Seq(outputs.auxEmbedding),
        projections = Seq(auxProjection)
      ),
      new SingleDenseTableFactorTemplate(
        variables = outputs => Seq(outputs.y, outputs.aux),
        table = pairTable
      )
    )
  }

  private def lookupEmbedding(table: ParameterTensor, index: Int): Tensor =
    Backend.squeeze(
      Backend.indexSelect(table.value, axis = 0, index = Backend.tensorLong(Seq(index), Seq(1))),
      axis = 0
    )

  private def at(tensor: Tensor, index: Int): Double =
    Backend.toDoubleSeq(tensor)(index)
}
