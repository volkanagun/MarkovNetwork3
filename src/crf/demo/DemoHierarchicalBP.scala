package crf.demo

import crf.factor.*
import crf.inference.LoopyBP
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.variable.*

import scala.util.Random

object DemoHierarchicalBP {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int], hidden: Int)

  def main(args: Array[String]): Unit = {
    val random = new Random(19L)

    val numLabels = 3
    val hiddenStates = 4
    val vocabSize = 9
    val embeddingDim = 8
    val datasetSize = 20

    val tokenEmbeddings = Parameters.fromTensor(makeTokenEmbeddings(vocabSize, numLabels, embeddingDim))
    val unary1 = Parameters.fromTensor(makeUnaryProjection(numLabels, embeddingDim, 2.5))
    val unary2 = Parameters.fromTensor(makeUnaryProjection(numLabels, embeddingDim, 2.5))
    val unary3 = Parameters.fromTensor(makeUnaryProjection(numLabels, embeddingDim, 2.5))
    val leftToHidden = Parameters.fromTensor(makeLeftToHidden(numLabels, hiddenStates, embeddingDim))
    val rightToHidden = Parameters.fromTensor(makeRightToHidden(numLabels, hiddenStates, embeddingDim))
    val hiddenToThird = Parameters.fromTensor(makeHiddenToThird(numLabels, hiddenStates, embeddingDim))

    val data = Vector.fill(datasetSize)(sampleExample(random, numLabels, hiddenStates))
    val inference = new LoopyBP(maxIterations = 12)

    val accuracy = data.zipWithIndex.map { case (example, idx) =>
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
      val beliefs = inference.run(model).marginals
      val predicted = labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / data.size

    println(s"Backend: ${Backend.deviceName}")
    println(f"Hierarchical loopy-BP accuracy: ${accuracy * 100.0}%.2f%%")
    println(
      "Interaction design: y1 and y2 both send messages into a latent interaction variable h12, " +
        "and h12 then interacts with y3 through a separate pairwise factor."
    )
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

    model.addFactor(new UnaryBPFactor(y1, labelScores(e1, unary1)))
    model.addFactor(new UnaryBPFactor(y2, labelScores(e2, unary2)))
    model.addFactor(new UnaryBPFactor(y3, labelScores(e3, unary3)))

    model.addFactor(new PairwiseBPFactor(y1, h12, labelHiddenScores(e1, leftToHidden)))
    model.addFactor(new PairwiseBPFactor(y2, h12, labelHiddenScores(e2, rightToHidden)))
    model.addFactor(new PairwiseBPFactor(h12, y3, hiddenLabelScores(e3, hiddenToThird)))

    (model, Seq(y1, y2, y3))
  }

  private def labelScores(embeddingVar: EmbeddingVar, projection: ParameterTensor): Tensor =
    Backend.einsum("d,dk->k", Seq(embeddingVar.currentEmbedding, projection.value))

  private def labelHiddenScores(embeddingVar: EmbeddingVar, projection: ParameterTensor): Tensor =
    Backend.einsum("d,dkh->kh", Seq(embeddingVar.currentEmbedding, projection.value))

  private def hiddenLabelScores(embeddingVar: EmbeddingVar, projection: ParameterTensor): Tensor =
    Backend.einsum("d,dhk->hk", Seq(embeddingVar.currentEmbedding, projection.value))

  private def discreteVar(idValue: Long, size: Int): DiscreteVar =
    DiscreteIndexVar(idValue, IndexDomain(size))

  private def makeTokenEmbeddings(vocabSize: Int, numLabels: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until vocabSize).flatMap { token =>
        val labelHint = token % numLabels
        (0 until embeddingDim).map(dim => if (dim == labelHint) 1.0 else 0.0)
      }
    Backend.tensorDouble(values, Seq(vocabSize, embeddingDim))
  }

  private def makeUnaryProjection(numLabels: Int, embeddingDim: Int, strength: Double): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).map { label =>
          if (dim == label) strength else -0.5
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels))
  }

  private def makeLeftToHidden(numLabels: Int, hiddenStates: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).flatMap { label =>
          (0 until hiddenStates).map { hidden =>
            if (dim == label && label == hidden % numLabels) 2.0 else -1.0
          }
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels, hiddenStates))
  }

  private def makeRightToHidden(numLabels: Int, hiddenStates: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).flatMap { label =>
          (0 until hiddenStates).map { hidden =>
            val expected = (hidden + 1) % numLabels
            if (dim == label && label == expected) 2.0 else -1.0
          }
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels, hiddenStates))
  }

  private def makeHiddenToThird(numLabels: Int, hiddenStates: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until hiddenStates).flatMap { hidden =>
          (0 until numLabels).map { label =>
            val y1 = hidden % numLabels
            val y2 = (hidden + 1) % numLabels
            val expected = (y1 + y2) % numLabels
            if (dim == expected && label == expected) 2.0 else -1.0
          }
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, hiddenStates, numLabels))
  }
}
