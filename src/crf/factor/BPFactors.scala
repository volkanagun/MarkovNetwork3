package crf.factor

import crf.tensor.*
import crf.variable.*

final class UnaryBPFactor(
                           val variable: DiscreteVar,
                           val scores: Tensor
                         ) extends LoopyBPFactor with MeanFieldFactor {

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

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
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
                                  ) extends LoopyBPFactor with MeanFieldFactor {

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

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor = {
    if (target != variable) {
      throw new IllegalArgumentException(s"UnaryEmbeddingBPFactor target ${target.id} is not ${variable.id}")
    }
    val embedding = beliefs.getOrElse(embeddingVar, embeddingVar.currentEmbedding)
    Backend.einsum("d,dk->k", Seq(embedding, projection.value))
  }
}

final class EmbeddingPairwiseBPFactor(
                                       val v1: DiscreteVar,
                                       val v2: DiscreteVar,
                                       val embeddingVar: EmbeddingVar,
                                       val projection: ParameterTensor
                                     ) extends DiscretePairwiseLoopyBPMessages
  with PairwiseMeanFieldMessages[DiscreteVar, DiscreteVar] {

  require(
    projection.value.shape == Seq(embeddingVar.shape.head, v1.domainSize, v2.domainSize),
    s"projection must have shape [${embeddingVar.shape.head}, ${v1.domainSize}, ${v2.domainSize}], got ${projection.value.shape}"
  )

  override protected def pairwiseInteraction(context: Map[Variable, Tensor]): Tensor = {
    val embedding = context.getOrElse(embeddingVar, embeddingVar.currentEmbedding)
    Backend.einsum("d,dij->ij", Seq(embedding, projection.value))
  }
}
