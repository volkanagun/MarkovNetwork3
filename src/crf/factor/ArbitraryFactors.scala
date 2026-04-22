package crf.factor

import crf.tensor.*
import crf.variable.*

final class DenseTableFactor(
                              val discreteVariables: Seq[DiscreteVar],
                              val table: ParameterTensor
                            ) extends MeanFieldFactor {

  require(discreteVariables.nonEmpty, "DenseTableFactor requires at least one variable")
  require(
    discreteVariables.length <= 26,
    s"DenseTableFactor currently supports up to 26 variables, got ${discreteVariables.length}"
  )

  override def variables: Seq[Variable] = discreteVariables

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val axes = axisNames(discreteVariables.length)
    val inputs = discreteVariables.map { v =>
      state.getOrElse(v, throw new IllegalArgumentException(s"Missing state for variable ${v.id}"))
    }
    Backend.einsum(s"$axes,${axes.mkString(",")}->", table.value +: inputs)
  }

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor = {
    val targetIndex = discreteVariables.indexWhere(_ == target)
    if (targetIndex < 0) {
      throw new IllegalArgumentException(s"Variable ${target.id} is not in this factor")
    }

    val axes = axisNames(discreteVariables.length)
    val inputAxes = discreteVariables.zipWithIndex.collect {
      case (_, idx) if idx != targetIndex => axes.charAt(idx).toString
    }
    val tensors = discreteVariables.zipWithIndex.collect {
      case (variable, idx) if idx != targetIndex =>
        beliefs.getOrElse(
          variable,
          throw new IllegalArgumentException(s"Missing belief for variable ${variable.id}")
        )
    }
    val equation =
      if (inputAxes.isEmpty) s"$axes->${axes.charAt(targetIndex)}"
      else s"$axes,${inputAxes.mkString(",")}->${axes.charAt(targetIndex)}"

    Backend.einsum(equation, table.value +: tensors)
  }

  private def axisNames(arity: Int): String =
    (0 until arity).map(i => ('a' + i).toChar).mkString
}

final class LabelEmbeddingFactor(
                                  val label: DiscreteVar,
                                  val embeddingVar: EmbeddingVar,
                                  val projection: ParameterTensor
                                ) extends MeanFieldFactor {

  require(
    projection.value.shape == Seq(embeddingVar.shape.head, label.domainSize),
    s"projection must have shape [${embeddingVar.shape.head}, ${label.domainSize}], got ${projection.value.shape}"
  )

  override def variables: Seq[Variable] = Seq(label, embeddingVar)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val labelBelief = state.getOrElse(
      label,
      throw new IllegalArgumentException(s"Missing state for label variable ${label.id}")
    )
    val embedding = state.getOrElse(embeddingVar, embeddingVar.currentEmbedding)
    Backend.einsum("d,dk,k->", Seq(embedding, projection.value, labelBelief))
  }

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor = {
    if (target != label) {
      throw new IllegalArgumentException(
        s"LabelEmbeddingFactor only provides mean-field scores for label variable ${label.id}"
      )
    }

    val embedding = beliefs.getOrElse(embeddingVar, embeddingVar.currentEmbedding)
    Backend.einsum("d,dk->k", Seq(embedding, projection.value))
  }
}

final class HierarchicalTensorFactor(
                                      val y1: DiscreteVar,
                                      val y2: DiscreteVar,
                                      val y3: DiscreteVar,
                                      val e1: EmbeddingVar,
                                      val e2: EmbeddingVar,
                                      val e3: EmbeddingVar,
                                      val leftProjection: ParameterTensor,
                                      val rightProjection: ParameterTensor,
                                      val thirdProjection: ParameterTensor
                                    ) extends MeanFieldFactor {

  private val hiddenRank = leftProjection.value.shape(1)
  private val labelSize = y1.domainSize

  require(y1.domainSize == y2.domainSize && y2.domainSize == y3.domainSize,
    "HierarchicalTensorFactor assumes a shared label cardinality for y1, y2, y3")
  require(
    leftProjection.value.shape == Seq(e1.shape.head, hiddenRank, labelSize),
    s"leftProjection must have shape [${e1.shape.head}, H, $labelSize], got ${leftProjection.value.shape}"
  )
  require(
    rightProjection.value.shape == Seq(e2.shape.head, hiddenRank, labelSize),
    s"rightProjection must have shape [${e2.shape.head}, H, $labelSize], got ${rightProjection.value.shape}"
  )
  require(
    thirdProjection.value.shape == Seq(e3.shape.head, hiddenRank, labelSize),
    s"thirdProjection must have shape [${e3.shape.head}, H, $labelSize], got ${thirdProjection.value.shape}"
  )

  override def variables: Seq[Variable] = Seq(y1, y2, y3, e1, e2, e3)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val q1 = state.getOrElse(y1, throw new IllegalArgumentException(s"Missing state for ${y1.id}"))
    val q2 = state.getOrElse(y2, throw new IllegalArgumentException(s"Missing state for ${y2.id}"))
    val q3 = state.getOrElse(y3, throw new IllegalArgumentException(s"Missing state for ${y3.id}"))

    val a = featureScores(e1, leftProjection)
    val b = featureScores(e2, rightProjection)
    val c = featureScores(e3, thirdProjection)

    Backend.einsum("hi,hj,hk,i,j,k->", Seq(a, b, c, q1, q2, q3))
  }

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor = {
    val q1 = beliefs.getOrElse(y1, throw new IllegalArgumentException(s"Missing belief for ${y1.id}"))
    val q2 = beliefs.getOrElse(y2, throw new IllegalArgumentException(s"Missing belief for ${y2.id}"))
    val q3 = beliefs.getOrElse(y3, throw new IllegalArgumentException(s"Missing belief for ${y3.id}"))

    val a = featureScores(e1, leftProjection)
    val b = featureScores(e2, rightProjection)
    val c = featureScores(e3, thirdProjection)

    target match {
      case v if v == y1 => Backend.einsum("hi,hj,hk,j,k->i", Seq(a, b, c, q2, q3))
      case v if v == y2 => Backend.einsum("hi,hj,hk,i,k->j", Seq(a, b, c, q1, q3))
      case v if v == y3 => Backend.einsum("hi,hj,hk,i,j->k", Seq(a, b, c, q1, q2))
      case _ =>
        throw new IllegalArgumentException(
          s"HierarchicalTensorFactor only provides local scores for ${y1.id}, ${y2.id}, ${y3.id}"
        )
    }
  }

  private def featureScores(embeddingVar: EmbeddingVar, projection: ParameterTensor): Tensor =
    Backend.einsum("d,dhk->hk", Seq(embeddingVar.currentEmbedding, projection.value))
}
