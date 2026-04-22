package crf.factor

import crf.variable._
import crf.tensor._

trait Factor {
  def variables: Seq[Variable]
}

trait ScalarFactor extends Factor {
  def energy(state: Map[Variable, Any]): Double
}

trait TensorFactor extends Factor {
  def tensorEnergy(state: Map[Variable, Tensor]): Tensor
}

trait UnaryFactor[V <: Variable] extends Factor {
  def variable: V
}

trait PairwiseFactor[V1 <: Variable, V2 <: Variable] extends Factor {
  def v1: V1
  def v2: V2
}

trait NeuralFactorLike extends TensorFactor {
  def parameters: Seq[ParameterTensor]
  def inputVariables: Seq[TensorVar]
  def outputVariable: Variable
  def forward(inputs: Seq[Tensor]): Tensor
  def prediction(state: Map[Variable, Tensor] = Map.empty): Tensor
  def supervisedLoss(target: Tensor): Tensor
}

trait LoopyBPFactor extends TensorFactor {
  def factorToVariableMessage(
                               target: Variable,
                               incomingVarToFactor: Map[Variable, Tensor]
                             ): Tensor
}

trait MeanFieldFactor extends TensorFactor {

  def meanFieldLocalScore(
                           target: Variable,
                           beliefs: Map[Variable, Tensor]
                         ): Tensor
}

trait LinearChainFactor extends TensorFactor {
  def logPartition(): Tensor
  def negativeLogLikelihood(labels: Tensor): Tensor
  def viterbiDecode(): Tensor
  def nodeMarginals(): Tensor
  def edgeMarginals(): Tensor
}
