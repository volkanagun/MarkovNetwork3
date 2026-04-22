package crf.factor

import crf.tensor.*
import crf.variable.*

final class UnaryBPFactor(
                           val variable: DiscreteVar,
                           val scores: Tensor
                         ) extends LoopyBPFactor {

  require(scores.shape == Seq(variable.domainSize),
    s"UnaryBPFactor scores must have shape [${variable.domainSize}], got ${scores.shape}")

  override def variables: Seq[Variable] = Seq(variable)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val assignment = state.getOrElse(
      variable,
      throw new IllegalArgumentException(s"Missing state for variable ${variable.id}")
    )
    Backend.sumAll(Backend.mul(assignment, scores))
  }

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    if (target != variable) {
      throw new IllegalArgumentException(s"UnaryBPFactor target ${target.id} is not ${variable.id}")
    }
    scores
  }
}

final class UnaryEmbeddingBPFactor(
                                    val variable: DiscreteVar,
                                    val embeddingVar: EmbeddingVar,
                                    val projection: ParameterTensor
                                  ) extends LoopyBPFactor {

  require(
    projection.value.shape == Seq(embeddingVar.shape.head, variable.domainSize),
    s"projection must have shape [${embeddingVar.shape.head}, ${variable.domainSize}], got ${projection.value.shape}"
  )

  override def variables: Seq[Variable] = Seq(variable)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val assignment = state.getOrElse(
      variable,
      throw new IllegalArgumentException(s"Missing state for variable ${variable.id}")
    )
    Backend.einsum("d,dk,k->", Seq(embeddingVar.currentEmbedding, projection.value, assignment))
  }

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    if (target != variable) {
      throw new IllegalArgumentException(s"UnaryEmbeddingBPFactor target ${target.id} is not ${variable.id}")
    }
    Backend.einsum("d,dk->k", Seq(embeddingVar.currentEmbedding, projection.value))
  }
}

final class EmbeddingPairwiseBPFactor(
                                       val v1: DiscreteVar,
                                       val v2: DiscreteVar,
                                       val embeddingVar: EmbeddingVar,
                                       val projection: ParameterTensor
                                     ) extends LoopyBPFactor {

  require(
    projection.value.shape == Seq(embeddingVar.shape.head, v1.domainSize, v2.domainSize),
    s"projection must have shape [${embeddingVar.shape.head}, ${v1.domainSize}, ${v2.domainSize}], got ${projection.value.shape}"
  )

  override def variables: Seq[Variable] = Seq(v1, v2)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val x1 = state.getOrElse(v1, throw new IllegalArgumentException(s"Missing state for variable ${v1.id}"))
    val x2 = state.getOrElse(v2, throw new IllegalArgumentException(s"Missing state for variable ${v2.id}"))
    Backend.einsum("d,dij,i,j->", Seq(embeddingVar.currentEmbedding, projection.value, x1, x2))
  }

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    val table = Backend.einsum("d,dij->ij", Seq(embeddingVar.currentEmbedding, projection.value))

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
