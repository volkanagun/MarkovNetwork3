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
}

final class GeneralPairwiseBPFactor(
                                     val v1: Variable,
                                     val v2: Variable,
                                     val interaction: ParameterTensor
                                   ) extends LoopyBPFactor {

  private val d1 = HigherOrderBPFactorSupport.variableDim(v1)
  private val d2 = HigherOrderBPFactorSupport.variableDim(v2)

  require(
    interaction.value.shape == Seq(d1, d2),
    s"interaction must have shape [$d1, $d2], got ${interaction.value.shape}"
  )

  override def variables: Seq[Variable] = Seq(v1, v2)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val x1 = HigherOrderBPFactorSupport.flattenState(
      v1,
      state.getOrElse(v1, throw new IllegalArgumentException(s"Missing state for variable ${v1.id}"))
    )
    val x2 = HigherOrderBPFactorSupport.flattenState(
      v2,
      state.getOrElse(v2, throw new IllegalArgumentException(s"Missing state for variable ${v2.id}"))
    )
    Backend.einsum("ab,a,b->", Seq(interaction.value, x1, x2))
  }

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    if (target == v1) {
      val x2 = HigherOrderBPFactorSupport.flattenState(
        v2,
        incomingVarToFactor.getOrElse(
          v2,
          throw new IllegalArgumentException(s"Missing incoming message from variable ${v2.id}")
        )
      )
      HigherOrderBPFactorSupport.reshapeForVariable(
        v1,
        Backend.einsum("ab,b->a", Seq(interaction.value, x2))
      )
    } else if (target == v2) {
      val x1 = HigherOrderBPFactorSupport.flattenState(
        v1,
        incomingVarToFactor.getOrElse(
          v1,
          throw new IllegalArgumentException(s"Missing incoming message from variable ${v1.id}")
        )
      )
      HigherOrderBPFactorSupport.reshapeForVariable(
        v2,
        Backend.einsum("ab,a->b", Seq(interaction.value, x1))
      )
    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }
}

final class TriplewiseBPFactor(
                                val v1: Variable,
                                val v2: Variable,
                                val v3: Variable,
                                val interaction: ParameterTensor
                              ) extends LoopyBPFactor {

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
}
