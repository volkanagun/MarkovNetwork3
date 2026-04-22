package crf.factor

import crf.tensor.*
import crf.variable.*

private object HigherOrderBPFactorSupport {
  def variableDim(variable: Variable): Int =
    variable match {
      case discrete: DiscreteVar => discrete.domainSize
      case tensor: TensorVar     => tensor.shape.product
      case other =>
        throw new IllegalArgumentException(
          s"Unsupported variable type for higher-order BP factor: ${other.getClass.getName}"
        )
    }

  def flattenState(variable: Variable, state: Tensor): Tensor =
    variable match {
      case _: DiscreteVar => state
      case tensor: TensorVar => Backend.reshape(state, Seq(tensor.shape.product))
      case other =>
        throw new IllegalArgumentException(
          s"Unsupported variable type for higher-order BP factor: ${other.getClass.getName}"
        )
    }

  def reshapeForVariable(variable: Variable, state: Tensor): Tensor =
    variable match {
      case _: DiscreteVar => state
      case tensor: TensorVar => Backend.reshape(state, tensor.shape)
      case other =>
        throw new IllegalArgumentException(
          s"Unsupported variable type for higher-order BP factor: ${other.getClass.getName}"
        )
    }

  def beliefOrCurrentValue(variable: Variable, beliefs: Map[Variable, Tensor]): Tensor =
    beliefs.getOrElse(
      variable,
      variable match {
        case tensor: TensorVar => TensorVarValue.currentValue(tensor)
        case _ =>
          throw new IllegalArgumentException(s"Missing belief for variable ${variable.id}")
      }
    )
}

final class GeneralPairwiseBPFactor(
                                     val v1: Variable,
                                     val v2: Variable,
                                     val interaction: ParameterTensor
                                   ) extends PairwiseContractionLoopyBPMessages[Variable, Variable]
  with PairwiseMeanFieldMessages[Variable, Variable] {

  private val d1 = HigherOrderBPFactorSupport.variableDim(v1)
  private val d2 = HigherOrderBPFactorSupport.variableDim(v2)

  require(
    interaction.value.shape == Seq(d1, d2),
    s"interaction must have shape [$d1, $d2], got ${interaction.value.shape}"
  )

  override protected def pairwiseInteraction(context: Map[Variable, Tensor]): Tensor =
    interaction.value
}

final class TriplewiseBPFactor(
                                val v1: Variable,
                                val v2: Variable,
                                val v3: Variable,
                                val interaction: ParameterTensor
                              ) extends LoopyBPFactor with MeanFieldFactor {

  private val d1 = HigherOrderBPFactorSupport.variableDim(v1)
  private val d2 = HigherOrderBPFactorSupport.variableDim(v2)
  private val d3 = HigherOrderBPFactorSupport.variableDim(v3)

  require(
    interaction.value.shape == Seq(d1, d2, d3),
    s"interaction must have shape [$d1, $d2, $d3], got ${interaction.value.shape}"
  )

  override def variables: Seq[Variable] = Seq(v1, v2, v3)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val x1 = HigherOrderBPFactorSupport.flattenState(
      v1,
      state.getOrElse(v1, throw new IllegalArgumentException(s"Missing state for variable ${v1.id}"))
    )
    val x2 = HigherOrderBPFactorSupport.flattenState(
      v2,
      state.getOrElse(v2, throw new IllegalArgumentException(s"Missing state for variable ${v2.id}"))
    )
    val x3 = HigherOrderBPFactorSupport.flattenState(
      v3,
      state.getOrElse(v3, throw new IllegalArgumentException(s"Missing state for variable ${v3.id}"))
    )
    Backend.einsum("abc,a,b,c->", Seq(interaction.value, x1, x2, x3))
  }

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    val x1 = incomingVarToFactor.get(v1).map(HigherOrderBPFactorSupport.flattenState(v1, _))
    val x2 = incomingVarToFactor.get(v2).map(HigherOrderBPFactorSupport.flattenState(v2, _))
    val x3 = incomingVarToFactor.get(v3).map(HigherOrderBPFactorSupport.flattenState(v3, _))

    if (target == v1) {
      HigherOrderBPFactorSupport.reshapeForVariable(
        v1,
        Backend.einsum(
          "abc,b,c->a",
          Seq(
            interaction.value,
            x2.getOrElse(throw new IllegalArgumentException(s"Missing incoming message from variable ${v2.id}")),
            x3.getOrElse(throw new IllegalArgumentException(s"Missing incoming message from variable ${v3.id}"))
          )
        )
      )
    } else if (target == v2) {
      HigherOrderBPFactorSupport.reshapeForVariable(
        v2,
        Backend.einsum(
          "abc,a,c->b",
          Seq(
            interaction.value,
            x1.getOrElse(throw new IllegalArgumentException(s"Missing incoming message from variable ${v1.id}")),
            x3.getOrElse(throw new IllegalArgumentException(s"Missing incoming message from variable ${v3.id}"))
          )
        )
      )
    } else if (target == v3) {
      HigherOrderBPFactorSupport.reshapeForVariable(
        v3,
        Backend.einsum(
          "abc,a,b->c",
          Seq(
            interaction.value,
            x1.getOrElse(throw new IllegalArgumentException(s"Missing incoming message from variable ${v1.id}")),
            x2.getOrElse(throw new IllegalArgumentException(s"Missing incoming message from variable ${v2.id}"))
          )
        )
      )
    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor = {
    val x1 = HigherOrderBPFactorSupport.flattenState(
      v1,
      HigherOrderBPFactorSupport.beliefOrCurrentValue(v1, beliefs)
    )
    val x2 = HigherOrderBPFactorSupport.flattenState(
      v2,
      HigherOrderBPFactorSupport.beliefOrCurrentValue(v2, beliefs)
    )
    val x3 = HigherOrderBPFactorSupport.flattenState(
      v3,
      HigherOrderBPFactorSupport.beliefOrCurrentValue(v3, beliefs)
    )

    if (target == v1) {
      HigherOrderBPFactorSupport.reshapeForVariable(
        v1,
        Backend.einsum("abc,b,c->a", Seq(interaction.value, x2, x3))
      )
    } else if (target == v2) {
      HigherOrderBPFactorSupport.reshapeForVariable(
        v2,
        Backend.einsum("abc,a,c->b", Seq(interaction.value, x1, x3))
      )
    } else if (target == v3) {
      HigherOrderBPFactorSupport.reshapeForVariable(
        v3,
        Backend.einsum("abc,a,b->c", Seq(interaction.value, x1, x2))
      )
    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }
}
