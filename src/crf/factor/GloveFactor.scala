package crf.factor

import crf.tensor.*
import crf.variable.*

/** Weighted regression of log co-occurrence on a word/context dot product and two biases. */
final class GloveFactor(
                         val word: LookupVar,
                         val context: LookupVar,
                         val wordBias: LookupVar,
                         val contextBias: LookupVar,
                         val outputVariable: TensorVar,
                         val lossWeight: Double
                       ) extends NeuralFactorLike {
  require(word.shape == context.shape && word.shape.size == 1,
    "GloVe word and context embeddings must be vectors of the same size")
  require(Seq(wordBias, contextBias, outputVariable).forall(_.shape == Seq(1)),
    "GloVe biases and output must have shape [1]")
  require(lossWeight > 0.0 && lossWeight <= 1.0, "GloVe loss weight must be in (0, 1]")

  override val inputVariables: Seq[LookupVar] = Seq(word, context, wordBias, contextBias)
  override def variables: Seq[Variable] = inputVariables :+ outputVariable
  override def parameters: Seq[ParameterTensor] = inputVariables.map(_.source).distinct

  override def forward(inputs: Seq[Tensor]): Tensor = {
    require(inputs.size == 4, "GloVe requires word and context embeddings and their biases")
    val dot = Backend.sumAll(Backend.mul(inputs(0), inputs(1)))
    Backend.add(Backend.reshape(dot, Seq(1)), Backend.add(inputs(2), inputs(3)))
  }

  override def prediction(state: Map[Variable, Tensor] = Map.empty): Tensor =
    forward(inputVariables.map(variable => PairwiseFactorSupport.beliefOrCurrentValue(variable, state)))

  override def supervisedLoss(target: Tensor): Tensor = weightedError(prediction(), target)

  override def batchedSupervisedLoss(factors: Seq[NeuralFactorLike], target: Tensor): Option[Tensor] =
    GloveFactor.batchedSupervisedLoss(factors, target)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor =
    Backend.mulScalar(weightedError(prediction(state), PairwiseFactorSupport.requiredState(outputVariable, state)), -0.5)

  private def weightedError(prediction: Tensor, target: Tensor): Tensor = {
    require(target.shape == outputVariable.shape, "GloVe target must have shape [1]")
    val residual = Backend.sub(prediction, target)
    Backend.mulScalar(Backend.sumAll(Backend.mul(residual, residual)), lossWeight)
  }

}

object GloveFactor {
  private[crf] final case class IndexedCooccurrence(
                                                   wordRows: Vector[Int],
                                                   contextRows: Vector[Int],
                                                   logCount: Double,
                                                   weight: Double
                                                 ) extends Serializable

  private[crf] final class IndexedLoss(
                                        wordIndices: Tensor,
                                        contextIndices: Tensor,
                                        targets: Tensor,
                                        weights: Tensor,
                                        count: Int
                                      ) {
    def apply(tables: Seq[ParameterTensor]): Tensor = {
      val errors = indexedSquaredErrors(tables, wordIndices, contextIndices, wordIndices, contextIndices, targets)
      Backend.mulScalar(Backend.sumAll(Backend.mul(errors, weights)), 1.0 / count)
    }
  }

  private[crf] def compileIndexedLoss(
                                       examples: Vector[IndexedCooccurrence],
                                       globalRows: Vector[Int]
                                     ): IndexedLoss = {
    val rows = globalRows.iterator.zipWithIndex.toMap
    val words = Vector.newBuilder[Int]
    val contexts = Vector.newBuilder[Int]
    val targets = Vector.newBuilder[Double]
    val weights = Vector.newBuilder[Double]

    examples.foreach { example =>
      val word = example.wordRows.map(rows)
      val context = example.contextRows.map(rows)
      val hasSubwords = word.size > 1 && context.size > 1

      words += word.head
      contexts += context.head
      targets += example.logCount
      weights += example.weight * (if (hasSubwords) 0.5 else 1.0)

      val subwordWeight =
        if (hasSubwords) example.weight * 0.5 / (word.size - 1) / (context.size - 1) else 0.0
      for {
        wordRow <- word.iterator.drop(1)
        contextRow <- context.iterator.drop(1)
      } {
        words += wordRow
        contexts += contextRow
        targets += example.logCount
        weights += subwordWeight
      }
    }

    val wordIndices = words.result()
    val contextIndices = contexts.result()
    val shape = Seq(wordIndices.size)
    new IndexedLoss(
      Backend.tensorLong(wordIndices, shape), Backend.tensorLong(contextIndices, shape),
      Backend.tensorDouble(targets.result(), shape), Backend.tensorDouble(weights.result(), shape), examples.size
    )
  }

  private[crf] def batchedSupervisedLoss(
                                         factors: Seq[NeuralFactorLike],
                                         target: Tensor
                                       ): Option[Tensor] =
    factors.headOption match {
      case Some(first: GloveFactor) if factors.size > 1 =>
        val pairs = factors.collect { case factor: GloveFactor => factor }
        val sameRegression = pairs.size == factors.size && pairs.forall { factor =>
          factor.outputVariable == first.outputVariable &&
            factor.lossWeight == first.lossWeight &&
            (factor.word.source eq first.word.source) &&
            (factor.context.source eq first.context.source) &&
            (factor.wordBias.source eq first.wordBias.source) &&
            (factor.contextBias.source eq first.contextBias.source)
        }
        Option.when(sameRegression)(()).map { _ =>
          require(target.shape == Seq(1), "GloVe target must have shape [1]")
          val errors = indexedSquaredErrors(
            first.inputVariables.map(_.source),
            Backend.tensorLong(pairs.map(_.word.lookupIndex), Seq(pairs.size)),
            Backend.tensorLong(pairs.map(_.context.lookupIndex), Seq(pairs.size)),
            Backend.tensorLong(pairs.map(_.wordBias.lookupIndex), Seq(pairs.size)),
            Backend.tensorLong(pairs.map(_.contextBias.lookupIndex), Seq(pairs.size)), target
          )
          Backend.mulScalar(Backend.meanAll(errors), first.lossWeight)
        }
      case _ => None
    }

  private def indexedSquaredErrors(
                                    tables: Seq[ParameterTensor],
                                    wordIndices: Tensor,
                                    contextIndices: Tensor,
                                    wordBiasIndices: Tensor,
                                    contextBiasIndices: Tensor,
                                    target: Tensor
                                  ): Tensor = {
    def rows(table: ParameterTensor, indices: Tensor): Tensor =
      Backend.indexSelect(table.value, axis = 0, index = indices)

    val words = rows(tables(0), wordIndices)
    val contexts = rows(tables(1), contextIndices)
    val wordBiases = rows(tables(2), wordBiasIndices)
    val contextBiases = rows(tables(3), contextBiasIndices)
    val dots = Backend.sum(Backend.mul(words, contexts), axis = 1)
    val biases = Backend.squeeze(Backend.add(wordBiases, contextBiases), axis = 1)
    val residual = Backend.sub(Backend.add(dots, biases), target)
    Backend.mul(residual, residual)
  }
}
