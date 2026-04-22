package crf.demo

import crf.factor.*
import crf.inference.LoopyBP
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.variable.*

import scala.util.Random

object DemoNeuralFactorBP {

  private final case class Example(token1: Int, token2: Int, y: Int, z: Int)

  def main(args: Array[String]): Unit = {
    val random = new Random(29L)

    val numLabels = 3
    val vocabSize = 9
    val embeddingDim = 4
    val datasetSize = 60

    val tokenEmbeddings = Parameters.fromTensor(makeTokenEmbeddings(vocabSize, numLabels, embeddingDim))
    val neuralWeight = Parameters.fromTensor(makeNeuralWeight(embeddingDim, numLabels))
    val neuralBias = Parameters.fromTensor(Backend.zeros(Seq(numLabels)))
    val pairTable = Parameters.fromTensor(makePairTable(numLabels))
    val zUnaryTable = Parameters.fromTensor(makeZUnaryTable(numLabels, embeddingDim))

    val data = Vector.fill(datasetSize)(sampleExample(random, numLabels))
    val inference = new LoopyBP(maxIterations = 10)

    val yAccuracy = data.zipWithIndex.map { case (example, idx) =>
      val (model, y, z) = buildModel(
        example = example,
        exampleId = idx.toLong,
        tokenEmbeddings = tokenEmbeddings,
        neuralWeight = neuralWeight,
        neuralBias = neuralBias,
        pairTable = pairTable,
        zUnaryTable = zUnaryTable,
        numLabels = numLabels,
        embeddingDim = embeddingDim
      )

      val beliefs = inference.run(model).marginals
      val predictedY = Backend.itemLong(Backend.argmax(beliefs(y), axis = 0)).toInt
      val predictedZ = Backend.itemLong(Backend.argmax(beliefs(z), axis = 0)).toInt

      Seq(predictedY == example.y, predictedZ == example.z).count(identity) / 2.0
    }.sum / datasetSize.toDouble

    println(s"Backend: ${Backend.deviceName}")
    println(f"Neural+BP mean accuracy: ${yAccuracy * 100.0}%.2f%%")
    println(
      "Design: NeuralFactor provides unary scores for y from tensor inputs, " +
        "and BP factors connect y with z through pairwise structure."
    )
  }

  private def sampleExample(random: Random, numLabels: Int): Example = {
    val y = random.nextInt(numLabels)
    val z = y
    val token1 = y + numLabels * random.nextInt(3)
    val token2 = (2 * y) % numLabels + numLabels * random.nextInt(3)
    Example(token1, token2, y, z)
  }

  private def buildModel(
                          example: Example,
                          exampleId: Long,
                          tokenEmbeddings: ParameterTensor,
                          neuralWeight: ParameterTensor,
                          neuralBias: ParameterTensor,
                          pairTable: ParameterTensor,
                          zUnaryTable: ParameterTensor,
                          numLabels: Int,
                          embeddingDim: Int
                        ): (FactorGraphModel, DiscreteVar, DiscreteVar) = {
    val model = new FactorGraphModel
    val tensorDomain = TensorDomain(Seq(embeddingDim))

    val y = DiscreteIndexVar(exampleId * 10 + 1, IndexDomain(numLabels))
    val z = DiscreteIndexVar(exampleId * 10 + 2, IndexDomain(numLabels))
    val e1 = LookupVar(exampleId * 10 + 3, example.token1, tokenEmbeddings, tensorDomain)
    val e2 = LookupVar(exampleId * 10 + 4, example.token2, tokenEmbeddings, tensorDomain)
    val ez = LookupVar(exampleId * 10 + 5, example.token1, tokenEmbeddings, tensorDomain)

    Seq(y, z, e1, e2, ez).foreach(model.addVariable)
    Seq(tokenEmbeddings, neuralWeight, neuralBias, pairTable, zUnaryTable).foreach(model.addParameter)

    model.addFactor(
      new NeuralFactor(
        inputVariables = Seq(e1, e2),
        outputVariable = y,
        weight = neuralWeight,
        bias = neuralBias,
        outputMode = NeuralOutputMode.DiscreteOutput(numLabels)
      )
    )
    model.addFactor(new UnaryBPFactor(z, Backend.einsum("d,dk->k", Seq(ez.currentEmbedding, zUnaryTable.value))))
    model.addFactor(new PairwiseBPFactor(y, z, pairTable.value))

    (model, y, z)
  }

  private def makeTokenEmbeddings(vocabSize: Int, numLabels: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until vocabSize).flatMap { token =>
        val yHint = token % numLabels
        val zHint = (2 * yHint) % numLabels
        Seq(
          if (yHint == 0) 1.0 else -1.0,
          if (yHint == 1) 1.0 else -1.0,
          if (yHint == 2) 1.0 else -1.0,
          if (zHint == 0) 0.5 else if (zHint == 1) -0.25 else 0.25
        ).take(embeddingDim)
      }
    Backend.tensorDouble(values, Seq(vocabSize, embeddingDim))
  }

  private def makeNeuralWeight(embeddingDim: Int, numLabels: Int): Tensor = {
    val inputDim = embeddingDim * 2
    val values =
      (0 until inputDim).flatMap { dim =>
        (0 until numLabels).map { label =>
          if (dim == label) 1.8
          else if (dim == embeddingDim + ((2 * label) % numLabels)) 1.0
          else -0.6
        }
      }
    Backend.tensorDouble(values, Seq(inputDim, numLabels))
  }

  private def makePairTable(numLabels: Int): Tensor = {
    val values =
      (0 until numLabels).flatMap { y =>
        (0 until numLabels).map { z =>
          if (y == z) 1.2 else -0.8
        }
      }
    Backend.tensorDouble(values, Seq(numLabels, numLabels))
  }

  private def makeZUnaryTable(numLabels: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).map { label =>
          if (dim == label) 1.0 else -0.4
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels))
  }
}
