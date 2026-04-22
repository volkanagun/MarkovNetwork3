package crf.model

import crf.factor.*
import crf.tensor.*
import crf.variable.*

private object StructuralTemplateSupport {
  def distinctParameters(parameters: Seq[ParameterTensor]): Seq[ParameterTensor] = {
    val collected = scala.collection.mutable.ArrayBuffer.empty[ParameterTensor]
    parameters.foreach { parameter =>
      if (!collected.exists(_ eq parameter)) {
        collected += parameter
      }
    }
    collected.toSeq
  }

  def requireSameSize(templateName: String, sizes: (String, Int)*): Unit = {
    val distinctSizes = sizes.map(_._2).distinct
    require(
      distinctSizes.size <= 1,
      s"$templateName requires aligned inputs, got ${sizes.map { case (name, size) => s"$name=$size" }.mkString(", ")}"
    )
  }

  def alignPerFactor[A](templateName: String, values: Seq[A], expectedSize: Int, valueName: String): Vector[A] = {
    val aligned = values.toVector
    if (expectedSize == 0) {
      Vector.empty
    } else if (aligned.size == expectedSize) {
      aligned
    } else if (aligned.size == 1) {
      Vector.fill(expectedSize)(aligned.head)
    } else {
      throw new IllegalArgumentException(
        s"$templateName requires $valueName count to be 1 or $expectedSize, got ${aligned.size}"
      )
    }
  }

  def rectangularGrid[A](templateName: String, grid: Seq[Seq[A]]): Vector[Vector[A]] = {
    val rows = grid.iterator.map(_.toVector).toVector
    require(rows.nonEmpty, s"$templateName requires at least one row")
    val width = rows.head.size
    require(width > 0, s"$templateName requires rows with at least one element")
    rows.foreach { row =>
      require(
        row.size == width,
        s"$templateName requires a rectangular grid, got row widths ${rows.map(_.size).mkString("[", ", ", "]")}"
      )
    }
    rows
  }
}

final case class Diamond[+A](
                              top: A,
                              left: A,
                              right: A,
                              bottom: A
                            )

final class AlignedLabelEmbeddingFactorTemplate[O](
                                                    labels: O => Seq[DiscreteVar],
                                                    embeddings: O => Seq[EmbeddingVar],
                                                    projections: Seq[ParameterTensor],
                                                    extraParameters: Seq[ParameterTensor] = Seq.empty
                                                  ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(projections ++ extraParameters)

  override def factors(outputs: O): Seq[Factor] = {
    val selectedLabels = labels(outputs).toVector
    val selectedEmbeddings = embeddings(outputs).toVector
    StructuralTemplateSupport.requireSameSize(
      "AlignedLabelEmbeddingFactorTemplate",
      "labels" -> selectedLabels.size,
      "embeddings" -> selectedEmbeddings.size
    )
    val alignedProjections =
      StructuralTemplateSupport.alignPerFactor(
        "AlignedLabelEmbeddingFactorTemplate",
        projections,
        selectedLabels.size,
        "projections"
      )

    selectedLabels.indices.map { index =>
      new LabelEmbeddingFactor(selectedLabels(index), selectedEmbeddings(index), alignedProjections(index))
    }
  }
}

final class AlignedUnaryEmbeddingBPFactorTemplate[O](
                                                      variables: O => Seq[DiscreteVar],
                                                      embeddings: O => Seq[EmbeddingVar],
                                                      projections: Seq[ParameterTensor],
                                                      extraParameters: Seq[ParameterTensor] = Seq.empty
                                                    ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(projections ++ extraParameters)

  override def factors(outputs: O): Seq[Factor] = {
    val selectedVariables = variables(outputs).toVector
    val selectedEmbeddings = embeddings(outputs).toVector
    StructuralTemplateSupport.requireSameSize(
      "AlignedUnaryEmbeddingBPFactorTemplate",
      "variables" -> selectedVariables.size,
      "embeddings" -> selectedEmbeddings.size
    )
    val alignedProjections =
      StructuralTemplateSupport.alignPerFactor(
        "AlignedUnaryEmbeddingBPFactorTemplate",
        projections,
        selectedVariables.size,
        "projections"
      )

    selectedVariables.indices.map { index =>
      new UnaryEmbeddingBPFactor(selectedVariables(index), selectedEmbeddings(index), alignedProjections(index))
    }
  }
}

final class AlignedEmbeddingPairwiseBPFactorTemplate[O](
                                                        leftVariables: O => Seq[DiscreteVar],
                                                        rightVariables: O => Seq[DiscreteVar],
                                                        embeddings: O => Seq[EmbeddingVar],
                                                        projections: Seq[ParameterTensor],
                                                        extraParameters: Seq[ParameterTensor] = Seq.empty
                                                      ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(projections ++ extraParameters)

  override def factors(outputs: O): Seq[Factor] = {
    val left = leftVariables(outputs).toVector
    val right = rightVariables(outputs).toVector
    val selectedEmbeddings = embeddings(outputs).toVector
    StructuralTemplateSupport.requireSameSize(
      "AlignedEmbeddingPairwiseBPFactorTemplate",
      "leftVariables" -> left.size,
      "rightVariables" -> right.size,
      "embeddings" -> selectedEmbeddings.size
    )
    val alignedProjections =
      StructuralTemplateSupport.alignPerFactor(
        "AlignedEmbeddingPairwiseBPFactorTemplate",
        projections,
        left.size,
        "projections"
      )

    left.indices.map { index =>
      new EmbeddingPairwiseBPFactor(left(index), right(index), selectedEmbeddings(index), alignedProjections(index))
    }
  }
}

final class SingleDenseTableFactorTemplate[O](
                                               variables: O => Seq[DiscreteVar],
                                               table: ParameterTensor,
                                               extraParameters: Seq[ParameterTensor] = Seq.empty
                                             ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(table +: extraParameters)

  override def factors(outputs: O): Seq[Factor] =
    Seq(new DenseTableFactor(variables(outputs), table))
}

final class SingleHierarchicalTensorFactorTemplate[O](
                                                       labels: O => Seq[DiscreteVar],
                                                       embeddings: O => Seq[EmbeddingVar],
                                                       leftProjection: ParameterTensor,
                                                       rightProjection: ParameterTensor,
                                                       thirdProjection: ParameterTensor,
                                                       extraParameters: Seq[ParameterTensor] = Seq.empty
                                                     ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(
      Seq(leftProjection, rightProjection, thirdProjection) ++ extraParameters
    )

  override def factors(outputs: O): Seq[Factor] = {
    val selectedLabels = labels(outputs).toVector
    val selectedEmbeddings = embeddings(outputs).toVector
    require(
      selectedLabels.size == 3 && selectedEmbeddings.size == 3,
      s"SingleHierarchicalTensorFactorTemplate requires exactly 3 labels and 3 embeddings, got " +
        s"${selectedLabels.size} labels and ${selectedEmbeddings.size} embeddings"
    )

    Seq(
      new HierarchicalTensorFactor(
        selectedLabels(0),
        selectedLabels(1),
        selectedLabels(2),
        selectedEmbeddings(0),
        selectedEmbeddings(1),
        selectedEmbeddings(2),
        leftProjection,
        rightProjection,
        thirdProjection
      )
    )
  }
}

final class SingleGeneralPairwiseBPFactorTemplate[O](
                                                      left: O => Variable,
                                                      right: O => Variable,
                                                      interaction: ParameterTensor,
                                                      extraParameters: Seq[ParameterTensor] = Seq.empty
                                                    ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(interaction +: extraParameters)

  override def factors(outputs: O): Seq[Factor] =
    Seq(new GeneralPairwiseBPFactor(left(outputs), right(outputs), interaction))
}

final class SingleTriplewiseBPFactorTemplate[O](
                                                 first: O => Variable,
                                                 second: O => Variable,
                                                 third: O => Variable,
                                                 interaction: ParameterTensor,
                                                 extraParameters: Seq[ParameterTensor] = Seq.empty
                                               ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(interaction +: extraParameters)

  override def factors(outputs: O): Seq[Factor] =
    Seq(new TriplewiseBPFactor(first(outputs), second(outputs), third(outputs), interaction))
}

final class SingleNeuralFactorTemplate[O](
                                           inputs: O => Seq[TensorVar],
                                           output: O => Variable,
                                           weight: ParameterTensor,
                                           mode: NeuralOutputMode,
                                           extraParameters: Seq[ParameterTensor] = Seq.empty
                                         ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(weight +: extraParameters)

  override def factors(outputs: O): Seq[Factor] =
    Seq(new NeuralFactor(inputs(outputs), output(outputs), weight, mode))
}

final class ChainPairwiseBPFactorTemplate[O](
                                              variables: O => Seq[DiscreteVar],
                                              tables: Seq[ParameterTensor],
                                              extraParameters: Seq[ParameterTensor] = Seq.empty
                                            ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(tables ++ extraParameters)

  override def factors(outputs: O): Seq[Factor] = {
    val chain = variables(outputs).toVector
    require(chain.size >= 2, "ChainPairwiseBPFactorTemplate requires at least two variables")
    val alignedTables =
      StructuralTemplateSupport.alignPerFactor(
        "ChainPairwiseBPFactorTemplate",
        tables,
        chain.size - 1,
        "tables"
      )

    chain.indices.dropRight(1).map { index =>
      new PairwiseBPFactor(chain(index), chain(index + 1), alignedTables(index).value)
    }
  }
}

object ChainPairwiseBPFactorTemplate {
  def shared[O](variables: O => Seq[DiscreteVar], table: ParameterTensor): ChainPairwiseBPFactorTemplate[O] =
    new ChainPairwiseBPFactorTemplate(variables, Seq(table))
}

final class GridPairwiseBPFactorTemplate[O](
                                             grid: O => Seq[Seq[DiscreteVar]],
                                             horizontalTable: ParameterTensor,
                                             verticalTable: ParameterTensor,
                                             extraParameters: Seq[ParameterTensor] = Seq.empty
                                           ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(Seq(horizontalTable, verticalTable) ++ extraParameters)

  override def factors(outputs: O): Seq[Factor] = {
    val rows = StructuralTemplateSupport.rectangularGrid("GridPairwiseBPFactorTemplate", grid(outputs))

    val horizontalFactors =
      rows.flatMap { row =>
        row.indices.dropRight(1).map { index =>
          new PairwiseBPFactor(row(index), row(index + 1), horizontalTable.value)
        }
      }

    val verticalFactors =
      rows.indices.dropRight(1).flatMap { rowIndex =>
        rows(rowIndex).indices.map { columnIndex =>
          new PairwiseBPFactor(rows(rowIndex)(columnIndex), rows(rowIndex + 1)(columnIndex), verticalTable.value)
        }
      }

    horizontalFactors ++ verticalFactors
  }
}

object GridPairwiseBPFactorTemplate {
  def shared[O](grid: O => Seq[Seq[DiscreteVar]], table: ParameterTensor): GridPairwiseBPFactorTemplate[O] =
    new GridPairwiseBPFactorTemplate(grid, table, table)
}

final class DiamondPairwiseBPFactorTemplate[O](
                                                diamond: O => Diamond[DiscreteVar],
                                                topLeft: ParameterTensor,
                                                topRight: ParameterTensor,
                                                leftBottom: ParameterTensor,
                                                rightBottom: ParameterTensor,
                                                extraParameters: Seq[ParameterTensor] = Seq.empty
                                              ) extends ModelSubtemplate[O] {

  override val parameters: Seq[ParameterTensor] =
    StructuralTemplateSupport.distinctParameters(
      Seq(topLeft, topRight, leftBottom, rightBottom) ++ extraParameters
    )

  override def factors(outputs: O): Seq[Factor] = {
    val shape = diamond(outputs)
    Seq(
      new PairwiseBPFactor(shape.top, shape.left, topLeft.value),
      new PairwiseBPFactor(shape.top, shape.right, topRight.value),
      new PairwiseBPFactor(shape.left, shape.bottom, leftBottom.value),
      new PairwiseBPFactor(shape.right, shape.bottom, rightBottom.value)
    )
  }
}

object DiamondPairwiseBPFactorTemplate {
  def shared[O](diamond: O => Diamond[DiscreteVar], table: ParameterTensor): DiamondPairwiseBPFactorTemplate[O] =
    new DiamondPairwiseBPFactorTemplate(diamond, table, table, table, table)
}
