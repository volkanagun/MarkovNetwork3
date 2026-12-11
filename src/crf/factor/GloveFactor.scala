package crf.factor

import crf.tensor.*
import crf.model.FactorGraphModel
import crf.inference.InferenceEngine
import crf.train.LBFGSExample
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

  /** Adapts compact co-occurrences to the ordinary L-BFGS loss interface.
    * The supplied model owns the word, context, word-bias and context-bias tables,
    * in that order. Rows map global co-occurrence indices into those tables.
    */
  private[crf] final class IndexedExample(
    val model: FactorGraphModel,
    examples: Vector[IndexedCooccurrence],
    rows: Vector[Int],
    cpuPool: java.util.concurrent.ForkJoinPool = null
  ) extends LBFGSExample {
    require(examples.nonEmpty, "GloVe requires at least one co-occurrence")
    require(rows.nonEmpty, "GloVe requires active embedding rows")
    require(model.parameters.size == 4, "GloVe requires four parameter tables")

    private lazy val indexedLoss = compileIndexedLoss(examples, rows, cpuPool = cpuPool)

    override def loss(inferenceFactory: () => InferenceEngine): Tensor =
      indexedLoss(model.parameters)
  }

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
                                       globalRows: Vector[Int],
                                       directIndices: Boolean = false,
                                       cpuPool: java.util.concurrent.ForkJoinPool = null
                                     ): IndexedLoss = {
    val rows = if (directIndices) Map.empty[Int, Int] else globalRows.iterator.zipWithIndex.toMap
    val offsets = new Array[Int](examples.size + 1)
    var size = 0L
    for (index <- examples.indices) {
      val example = examples(index)
      size += 1L + (example.wordRows.size - 1).toLong * (example.contextRows.size - 1)
      require(size <= Int.MaxValue, "GloVe expanded batch is too large")
      offsets(index + 1) = size.toInt
    }
    val words = new Array[Int](size.toInt)
    val contexts = new Array[Int](size.toInt)
    val targets = new Array[Double](size.toInt)
    val weights = new Array[Double](size.toInt)

    // Workers share primitive arrays and fill disjoint ranges. No CUDA calls occur here.
    class FillPairs(from: Int, until: Int) extends java.util.concurrent.RecursiveAction {
      override def compute(): Unit = {
        if (cpuPool != null && until - from > 1 && offsets(until) - offsets(from) > 65536) {
          val middle = from + (until - from) / 2
          val left = new FillPairs(from, middle)
          val right = new FillPairs(middle, until)
          java.util.concurrent.ForkJoinTask.invokeAll(left, right)
        } else {
          var index = from
          while (index < until) {
            val example = examples(index)
            val word = if (directIndices) example.wordRows else example.wordRows.map(rows)
            val context = if (directIndices) example.contextRows else example.contextRows.map(rows)
            val hasSubwords = word.size > 1 && context.size > 1
            var offset = offsets(index)
            words(offset) = word.head
            contexts(offset) = context.head
            targets(offset) = example.logCount
            weights(offset) = example.weight * (if (hasSubwords) 0.5 else 1.0)
            offset += 1
            val subwordWeight =
              if (hasSubwords) example.weight * 0.5 / (word.size - 1) / (context.size - 1) else 0.0
            var w = 1
            while (w < word.size) {
              var c = 1
              while (c < context.size) {
                words(offset) = word(w)
                contexts(offset) = context(c)
                targets(offset) = example.logCount
                weights(offset) = subwordWeight
                offset += 1
                c += 1
              }
              w += 1
            }
            index += 1
          }
        }
      }
    }
    val fill = new FillPairs(0, examples.size)
    if (cpuPool == null) fill.compute() else cpuPool.invoke(fill)
    // Primitive storage avoids millions of boxed values during Cartesian expansion.
    val shape = Seq(size.toInt)
    new IndexedLoss(
      Backend.tensorLong(scala.collection.immutable.ArraySeq.unsafeWrapArray(words), shape),
      Backend.tensorLong(scala.collection.immutable.ArraySeq.unsafeWrapArray(contexts), shape),
      Backend.tensorDouble(scala.collection.immutable.ArraySeq.unsafeWrapArray(targets), shape),
      Backend.tensorDouble(scala.collection.immutable.ArraySeq.unsafeWrapArray(weights), shape), examples.size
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
