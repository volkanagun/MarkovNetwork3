package crf.model

import crf.variable.*
import crf.factor.*
import crf.tensor.*

import scala.collection.mutable

final class FactorGraphModel {

  private val _variables  = mutable.ArrayBuffer.empty[Variable]
  private val _factors    = mutable.ArrayBuffer.empty[Factor]
  private val _parameters = mutable.ArrayBuffer.empty[ParameterTensor]

  def variables: Seq[Variable] = _variables.toSeq
  def factors: Seq[Factor] = _factors.toSeq
  def parameters: Seq[ParameterTensor] = _parameters.toSeq

  def addVariable(v: Variable): Unit =
    _variables += v

  def addFactor(f: Factor): Unit =
    _factors += f

  def addParameter(p: ParameterTensor): Unit =
    _parameters += p

  /**
   * Computes total scalar energy from all ScalarFactor instances.
   *
   * Throws if the model contains any factor that is not a ScalarFactor.
   */
  def energy(state: Map[Variable, Any]): Double = {
    if (_factors.isEmpty) 0.0
    else {
      _factors.map {
        case f: ScalarFactor =>
          f.energy(state)

        case f =>
          throw new UnsupportedOperationException(
            s"Factor ${f.getClass.getName} does not implement ScalarFactor; " +
              s"scalar energy is not available for this model."
          )
      }.sum
    }
  }

  def scalarEnergy(state: Map[Variable, Any]): Double = {
    if (_factors.isEmpty) 0.0
    else scalarFactors.map(_.energy(state)).sum
  }

  def totalTensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val fs = tensorFactors
    if (fs.isEmpty)
      throw new IllegalStateException("No TensorFactor in model")
    fs.map(_.tensorEnergy(state)).reduce(Backend.add)
  }

  /**
   * Computes total tensor energy from all TensorFactor instances.
   *
   * Throws if the model contains any factor that is not a TensorFactor.
   */
  def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    if (_factors.isEmpty) {
      throw new IllegalStateException(
        "Cannot compute tensorEnergy on an empty model because no tensor shape can be inferred."
      )
    } else {
      val energies = _factors.map {
        case f: TensorFactor =>
          f.tensorEnergy(state)

        case f =>
          throw new UnsupportedOperationException(
            s"Factor ${f.getClass.getName} does not implement TensorFactor; " +
              s"tensor energy is not available for this model."
          )
      }

      energies.reduce(Backend.add)
    }
  }

  /**
   * Returns only scalar-capable factors.
   */
  def scalarFactors: Seq[ScalarFactor] =
    _factors.collect { case f: ScalarFactor => f }.toSeq

  /**
   * Returns only tensor-capable factors.
   */
  def tensorFactors: Seq[TensorFactor] =
    _factors.collect { case f: TensorFactor => f }.toSeq

  /**
   * Returns only mean-field-capable factors.
   */
  def meanFieldFactors: Seq[MeanFieldFactor] =
    _factors.collect { case f: MeanFieldFactor => f }.toSeq

  /**
   * Returns only loopy-BP-capable factors.
   */
  def loopyBPFactors: Seq[LoopyBPFactor] =
    _factors.collect { case f: LoopyBPFactor => f }.toSeq

  /**
   * Convenience checks.
   */
  def supportsScalarEnergy: Boolean =
    _factors.forall(_.isInstanceOf[ScalarFactor])

  def supportsTensorEnergy: Boolean =
    _factors.forall(_.isInstanceOf[TensorFactor])
}