package crf.demo

import crf.factor.NeuralOutputMode
import crf.inference.LoopyBP
import crf.model.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoNeuralFactorBP {

  private final case class Example(token1: Int, token2: Int, y: Int, z: Int)
  private final case class Outputs(y: DiscreteVar, z: DiscreteVar, inputs: Seq[LookupVar], zEmbedding: LookupVar)

  private final case class NeuralBPParams(
                                           tokenEmbeddings: ParameterTensor,
                                           neuralWeight: ParameterTensor,
                                           pairTable: ParameterTensor,
                                           zUnaryProjection: ParameterTensor
                                         )

  def main(args: Array[String]): Unit = {
    val random = new Random(29L)

    val numLabels = 3
    val vocabSize = 9
    val embeddingDim = 4
    val trainSize = 48
    val testSize = 16

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    runSupervisedLBFGSCase(
      trainData = trainData,
      testData = testData,
      params = initParams(vocabSize, numLabels, embeddingDim, seed = 41L),
      numLabels = numLabels,
      embeddingDim = embeddingDim
    )

    runSemiSupervisedSampleRankCase(
      trainData = trainData,
      testData = testData,
      params = initParams(vocabSize, numLabels, embeddingDim, seed = 73L),
      numLabels = numLabels,
      embeddingDim = embeddingDim
    )
  }

  private def runSupervisedLBFGSCase(
                                      trainData: Seq[Example],
                                      testData: Seq[Example],
                                      params: NeuralBPParams,
                                      numLabels: Int,
                                      embeddingDim: Int
                                    ): Unit = {
    val template = modelTemplate(params, numLabels, embeddingDim)
    val sharedModel = template.sharedModel

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      template.supervisedInferenceExampleWithId(example, idx.toLong) { (currentExample, outputs) =>
        Map(outputs.y -> currentExample.y, outputs.z -> currentExample.z)
      }
    }

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new LoopyBP(maxIterations = 8),
      maxIterations = 10,
      initialStepSize = 0.7
    )
    val report = trainer.trainExamples(sharedModel, trainingExamples)
    val (yAccuracy, jointAccuracy) = evaluate(testData, template)

    println(s"Backend: ${report.backend}")
    println(
      f"NeuralFactor supervised BP loss: first=${report.losses.head}%.4f " +
        f"last=${report.losses.last}%.4f evals=${report.losses.size}"
    )
    println(f"NeuralFactor supervised y accuracy: ${yAccuracy * 100.0}%.2f%%")
    println(f"NeuralFactor supervised joint accuracy: ${jointAccuracy * 100.0}%.2f%%")
  }

  private def runSemiSupervisedSampleRankCase(
                                               trainData: Seq[Example],
                                               testData: Seq[Example],
                                               params: NeuralBPParams,
                                               numLabels: Int,
                                               embeddingDim: Int
                                             ): Unit = {
    val template = modelTemplate(params, numLabels, embeddingDim)
    val sharedModel = template.sharedModel

    val semiSupervisedExamples = trainData.zipWithIndex.map { case (example, idx) =>
      template.semiSupervisedBPExample(example) { (currentExample, outputs) =>
        val discreteTargets =
          if (idx % 4 == 0) Map[DiscreteVar, Int](outputs.y -> currentExample.y, outputs.z -> currentExample.z)
          else Map[DiscreteVar, Int](outputs.z -> currentExample.z)

        val unlabeledDiscreteVariables =
          if (idx % 4 == 0) Seq.empty[DiscreteVar]
          else Seq(outputs.y)

        (discreteTargets, unlabeledDiscreteVariables)
      }
    }

    val trainer = new SampleRank(
      inferenceFactory = () => new LoopyBP(maxIterations = 8),
      epochs = 10,
      stepSize = 0.05,
      confidenceThreshold = 0.45,
      unlabeledWeight = 0.35,
      margin = 0.7,
      seed = 19L
    )
    val report = trainer.trainExamples(sharedModel, semiSupervisedExamples)
    val (yAccuracy, jointAccuracy) = evaluate(testData, template)

    println(
      f"NeuralFactor SampleRank loss: first=${report.losses.headOption.getOrElse(0.0)}%.4f " +
        f"last=${report.losses.lastOption.getOrElse(0.0)}%.4f updates=${report.losses.size}"
    )
    println(f"NeuralFactor SampleRank y accuracy: ${yAccuracy * 100.0}%.2f%%")
    println(f"NeuralFactor SampleRank joint accuracy: ${jointAccuracy * 100.0}%.2f%%")
    println("Design: NeuralFactor scores y from tensor inputs, and BP structure propagates supervision through z.")
  }

  private def evaluate(
                        data: Seq[Example],
                        template: ModelTemplate[Example, Outputs]
                      ): (Double, Double) = {
    val inference = new LoopyBP(maxIterations = 10)

    val yAccuracy = data.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 20_000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predictedY = Backend.itemLong(Backend.argmax(beliefs(instance.outputs.y), axis = 0)).toInt
      if (predictedY == example.y) 1.0 else 0.0
    }.sum / data.size.toDouble

    val jointAccuracy = data.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 30_000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predictedY = Backend.itemLong(Backend.argmax(beliefs(instance.outputs.y), axis = 0)).toInt
      val predictedZ = Backend.itemLong(Backend.argmax(beliefs(instance.outputs.z), axis = 0)).toInt
      if (predictedY == example.y && predictedZ == example.z) 1.0 else 0.0
    }.sum / data.size.toDouble

    (yAccuracy, jointAccuracy)
  }

  private def sampleExample(random: Random, numLabels: Int): Example = {
    val y = random.nextInt(numLabels)
    val z = y
    val token1 = y + numLabels * random.nextInt(3)
    val token2 = ((y + 1) % numLabels) + numLabels * random.nextInt(3)
    Example(token1, token2, y, z)
  }

  private def initParams(
                          vocabSize: Int,
                          numLabels: Int,
                          embeddingDim: Int,
                          seed: Long
                        ): NeuralBPParams = {
    val random = new Random(seed)

    def rand(scale: Double): Double = (random.nextDouble() * 2.0 - 1.0) * scale

    val embeddingValues =
      (0 until vocabSize).flatMap { token =>
        val labelHint = token % numLabels
        Seq(
          if (labelHint == 0) 1.0 else -1.0,
          if (labelHint == 1) 1.0 else -1.0,
          if (labelHint == 2) 1.0 else -1.0,
          if (((labelHint + 1) % numLabels) == 0) 0.4 else if (((labelHint + 1) % numLabels) == 1) -0.2 else 0.2
        ).take(embeddingDim).map(_ + rand(0.15))
      }

    val tokenEmbeddings =
      Parameters.fromTensor(Backend.tensorDouble(embeddingValues, Seq(vocabSize, embeddingDim)))

    val neuralWeight = Parameters.randn(Seq(embeddingDim * 2, numLabels), scale = 0.2)
    val pairTable = Parameters.randn(Seq(numLabels, numLabels), scale = 0.1)
    val zUnaryProjection = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)

    NeuralBPParams(tokenEmbeddings, neuralWeight, pairTable, zUnaryProjection)
  }

  private def modelTemplate(
                             params: NeuralBPParams,
                             numLabels: Int,
                             embeddingDim: Int
                           ): ModelTemplate[Example, Outputs] = {
    val tokenEmbeddings =
      new LookupTensorStateTemplate[Outputs](params.tokenEmbeddings, TensorDomain(Seq(embeddingDim)))

    new ModelTemplate[Example, Outputs]()({ builder =>
      val inputs = builder.lookupSeq(Seq(builder.example.token1, builder.example.token2), tokenEmbeddings)
      Outputs(
        y = builder.discrete(numLabels),
        z = builder.discrete(numLabels),
        inputs = inputs,
        zEmbedding = builder.lookup(builder.example.token1, tokenEmbeddings)
      )
    }).withSubtemplates(
      tokenEmbeddings,
      new SingleNeuralFactorTemplate(
        inputs = _.inputs,
        output = _.y,
        weight = params.neuralWeight,
        mode = NeuralOutputMode.DiscreteOutput(numLabels)
      ),
      new AlignedUnaryEmbeddingBPFactorTemplate(
        variables = outputs => Seq(outputs.z),
        embeddings = outputs => Seq(outputs.zEmbedding),
        projections = Seq(params.zUnaryProjection)
      ),
      ChainPairwiseBPFactorTemplate.shared(
        variables = outputs => Seq(outputs.y, outputs.z),
        table = params.pairTable
      )
    )
  }
}
