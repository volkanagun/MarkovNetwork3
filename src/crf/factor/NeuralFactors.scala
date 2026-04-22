package crf.factor

import crf.tensor.*
import crf.variable.*

enum NeuralOutputMode {
  case TensorOutput(outputShape: Seq[Int])
  case DiscreteOutput(domainSize: Int)
}

final class NeuralFactor(
                          val inputVariables: Seq[TensorVar],
                          val outputVariable: Variable,
                          val weight: ParameterTensor,
                          val bias: ParameterTensor,
                          val outputMode: NeuralOutputMode
                        ) extends NeuralFactorLike with LoopyBPFactor with MeanFieldFactor {

  require(inputVariables.nonEmpty, "NeuralFactor requires at least one tensor input")

  private val inputDim = inputVariables.map(_.shape.product).sum
  private val outputDim = outputMode match {
    case NeuralOutputMode.TensorOutput(shape) => shape.product
    case NeuralOutputMode.DiscreteOutput(size) => size
  }

  require(
    weight.value.shape == Seq(inputDim, outputDim),
    s"weight must have shape [$inputDim, $outputDim], got ${weight.value.shape}"
  )
  require(
    bias.value.shape == Seq(outputDim),
    s"bias must have shape [$outputDim], got ${bias.value.shape}"
  )

  outputMode match {
    case NeuralOutputMode.TensorOutput(shape) =>
      outputVariable match {
        case tensorVar: TensorVar =>
          require(
            tensorVar.shape == shape,
            s"Tensor output variable ${tensorVar.id} must have shape ${shape.mkString("[", ", ", "]")}, got ${tensorVar.shape.mkString("[", ", ", "]")}"
          )
        case other =>
          throw new IllegalArgumentException(
            s"TensorOutput mode requires a TensorVar, got ${other.getClass.getName}"
          )
      }
    case NeuralOutputMode.DiscreteOutput(size) =>
      outputVariable match {
        case discreteVar: DiscreteVar =>
          require(
            discreteVar.domainSize == size,
            s"Discrete output variable ${discreteVar.id} must have domain size $size, got ${discreteVar.domainSize}"
          )
        case other =>
          throw new IllegalArgumentException(
            s"DiscreteOutput mode requires a DiscreteVar, got ${other.getClass.getName}"
          )
      }
  }

  override def variables: Seq[Variable] = Seq(outputVariable)

  override def parameters: Seq[ParameterTensor] = Seq(weight, bias)

  override def forward(inputs: Seq[Tensor]): Tensor = {
    require(inputs.length == inputVariables.length,
      s"NeuralFactor expected ${inputVariables.length} inputs, got ${inputs.length}")

    val flatInput = flattenInputs(inputs)
    val logits = Backend.add(Backend.matmul(flatInput, weight.value), bias.value)

    outputMode match {
      case NeuralOutputMode.TensorOutput(shape) => Backend.reshape(logits, shape)
      case NeuralOutputMode.DiscreteOutput(_)   => logits
    }
  }

  override def prediction(state: Map[Variable, Tensor] = Map.empty): Tensor = {
    val inputs = inputVariables.map { variable =>
      state.getOrElse(variable, TensorVarValue.currentValue(variable))
    }
    forward(inputs)
  }

  override def supervisedLoss(target: Tensor): Tensor =
    outputMode match {
      case NeuralOutputMode.TensorOutput(shape) =>
        require(
          target.shape == shape,
          s"Tensor target must have shape ${shape.mkString("[", ", ", "]")}, got ${target.shape.mkString("[", ", ", "]")}"
        )
        val diff = Backend.sub(prediction(), target)
        Backend.meanAll(Backend.mul(diff, diff))

      case NeuralOutputMode.DiscreteOutput(size) =>
        require(
          target.shape == Seq(size),
          s"Discrete target must have shape [$size], got ${target.shape}"
        )
        val logits = prediction()
        val logPartition = Backend.logSumExp(logits, axis = 0)
        val targetScore = Backend.sumAll(Backend.mul(target, logits))
        Backend.sub(logPartition, targetScore)
    }

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor =
    outputMode match {
      case NeuralOutputMode.TensorOutput(_) =>
        val actual = state.getOrElse(
          outputVariable,
          throw new IllegalArgumentException(s"Missing state for output variable ${outputVariable.id}")
        )
        val diff = Backend.sub(actual, prediction(state))
        Backend.mulScalar(Backend.sumAll(Backend.mul(diff, diff)), -0.5)

      case NeuralOutputMode.DiscreteOutput(_) =>
        val belief = state.getOrElse(
          outputVariable,
          throw new IllegalArgumentException(s"Missing state for output variable ${outputVariable.id}")
        )
        Backend.sumAll(Backend.mul(prediction(state), belief))
    }

  override def meanFieldLocalScore(
                                    target: Variable,
                                    beliefs: Map[Variable, Tensor]
                                  ): Tensor =
    outputMode match {
      case NeuralOutputMode.DiscreteOutput(_) if target == outputVariable =>
        prediction(beliefs)
      case NeuralOutputMode.TensorOutput(_) =>
        throw new UnsupportedOperationException(
          s"NeuralFactor with tensor output ${outputVariable.id} does not provide mean-field discrete scores"
        )
      case _ =>
        throw new IllegalArgumentException(s"Target variable ${target.id} is not the neural factor output")
    }

  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    if (target != outputVariable) {
      throw new IllegalArgumentException(s"Target variable ${target.id} is not the neural factor output")
    }
    prediction()
  }

  def predictedDistribution(state: Map[Variable, Tensor] = Map.empty): Tensor =
    outputMode match {
      case NeuralOutputMode.DiscreteOutput(_) => Backend.softmax(prediction(state), axis = 0)
      case NeuralOutputMode.TensorOutput(_) =>
        throw new UnsupportedOperationException(
          s"predictedDistribution is only defined for discrete-output NeuralFactor"
        )
    }

  private def flattenInputs(inputs: Seq[Tensor]): Tensor = {
    val flattened = inputs.map(tensor => Backend.reshape(tensor, Seq(tensor.shape.product)))
    if (flattened.length == 1) flattened.head
    else Backend.concat(flattened, axis = 0)
  }
}
