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

object PairwiseFactorSupport {
  def requiredState(variable: Variable, state: Map[Variable, Tensor]): Tensor =
    state.getOrElse(variable, throw new IllegalArgumentException(s"Missing state for variable ${variable.id}"))

  def beliefOrCurrentValue(variable: Variable, beliefs: Map[Variable, Tensor]): Tensor =
    beliefs.getOrElse(
      variable,
      variable match {
        case tensor: TensorVar => TensorVarValue.currentValue(tensor)
        case _ =>
          throw new IllegalArgumentException(s"Missing belief for variable ${variable.id}")
      }
    )

  def flattenState(variable: Variable, state: Tensor): Tensor =
    variable match {
      case _: DiscreteVar => state
      case tensor: TensorVar => Backend.reshape(state, Seq(tensor.shape.product))
      case other =>
        throw new IllegalArgumentException(
          s"Unsupported variable type for pairwise factor: ${other.getClass.getName}"
        )
    }

  def reshapeForVariable(variable: Variable, state: Tensor): Tensor =
    variable match {
      case _: DiscreteVar => state
      case tensor: TensorVar => Backend.reshape(state, tensor.shape)
      case other =>
        throw new IllegalArgumentException(
          s"Unsupported variable type for pairwise factor: ${other.getClass.getName}"
        )
    }
}

trait PairwiseTensorInteractionFactor[V1 <: Variable, V2 <: Variable]
  extends PairwiseFactor[V1, V2] with TensorFactor {

  protected def pairwiseInteraction(context: Map[Variable, Tensor]): Tensor

  override def variables: Seq[Variable] = Seq(v1, v2)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val x1 = PairwiseFactorSupport.flattenState(v1, PairwiseFactorSupport.requiredState(v1, state))
    val x2 = PairwiseFactorSupport.flattenState(v2, PairwiseFactorSupport.requiredState(v2, state))
    Backend.einsum("ab,a,b->", Seq(pairwiseInteraction(state), x1, x2))
  }
}

trait PairwiseMeanFieldMessages[V1 <: Variable, V2 <: Variable]
  extends PairwiseTensorInteractionFactor[V1, V2] with MeanFieldFactor {

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor = {
    val interaction = pairwiseInteraction(beliefs)

    if (target == v1) {
      val x2 = PairwiseFactorSupport.flattenState(
        v2,
        PairwiseFactorSupport.beliefOrCurrentValue(v2, beliefs)
      )
      PairwiseFactorSupport.reshapeForVariable(
        v1,
        Backend.einsum("ab,b->a", Seq(interaction, x2))
      )
    } else if (target == v2) {
      val x1 = PairwiseFactorSupport.flattenState(
        v1,
        PairwiseFactorSupport.beliefOrCurrentValue(v1, beliefs)
      )
      PairwiseFactorSupport.reshapeForVariable(
        v2,
        Backend.einsum("ab,a->b", Seq(interaction, x1))
      )
    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }
}

trait PairwiseContractionLoopyBPMessages[V1 <: Variable, V2 <: Variable]
  extends PairwiseTensorInteractionFactor[V1, V2] with LoopyBPFactor {

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    val interaction = pairwiseInteraction(incomingVarToFactor)

    if (target == v1) {
      val x2 = PairwiseFactorSupport.flattenState(
        v2,
        incomingVarToFactor.getOrElse(
          v2,
          throw new IllegalArgumentException(s"Missing incoming message from variable ${v2.id}")
        )
      )
      PairwiseFactorSupport.reshapeForVariable(
        v1,
        Backend.einsum("ab,b->a", Seq(interaction, x2))
      )
    } else if (target == v2) {
      val x1 = PairwiseFactorSupport.flattenState(
        v1,
        incomingVarToFactor.getOrElse(
          v1,
          throw new IllegalArgumentException(s"Missing incoming message from variable ${v1.id}")
        )
      )
      PairwiseFactorSupport.reshapeForVariable(
        v2,
        Backend.einsum("ab,a->b", Seq(interaction, x1))
      )
    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }
}

trait DiscretePairwiseLoopyBPMessages
  extends PairwiseTensorInteractionFactor[DiscreteVar, DiscreteVar] with LoopyBPFactor {

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    val table = pairwiseInteraction(incomingVarToFactor)

    if (target == v1) {
      val msgFromV2 = incomingVarToFactor.getOrElse(
        v2,
        throw new IllegalArgumentException(s"Missing incoming message from variable ${v2.id}")
      )
      val msgExp = Backend.unsqueeze(msgFromV2, axis = 0)
      val scores = Backend.add(table, msgExp)
      Backend.logSumExp(scores, axis = 1)
    } else if (target == v2) {
      val msgFromV1 = incomingVarToFactor.getOrElse(
        v1,
        throw new IllegalArgumentException(s"Missing incoming message from variable ${v1.id}")
      )
      val msgExp = Backend.unsqueeze(msgFromV1, axis = 1)
      val scores = Backend.add(table, msgExp)
      Backend.logSumExp(scores, axis = 0)
    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }
}

trait NeuralFactorLike extends TensorFactor {
  def parameters: Seq[ParameterTensor]
  def inputVariables: Seq[TensorVar]
  def outputVariable: Variable
  def forward(inputs: Seq[Tensor]): Tensor
  def prediction(state: Map[Variable, Tensor] = Map.empty): Tensor
  def supervisedLoss(target: Tensor): Tensor

  /** Optional optimized loss for a homogeneous batch of factors. */
  def batchedSupervisedLoss(factors: Seq[NeuralFactorLike], target: Tensor): Option[Tensor] = None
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
