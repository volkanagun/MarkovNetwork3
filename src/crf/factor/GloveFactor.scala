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

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor =
    Backend.mulScalar(weightedError(prediction(state), PairwiseFactorSupport.requiredState(outputVariable, state)), -0.5)

  private def weightedError(prediction: Tensor, target: Tensor): Tensor = {
    require(target.shape == outputVariable.shape, "GloVe target must have shape [1]")
    val residual = Backend.sub(prediction, target)
    Backend.mulScalar(Backend.sumAll(Backend.mul(residual, residual)), lossWeight)
  }
}
