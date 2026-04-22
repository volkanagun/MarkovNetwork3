package crf.variable

import crf.tensor.Tensor

trait Domain[+A]

trait IndexedDomain[+A] extends Domain[A] {
  def size: Int
  def value(index: Int): A
  def values: IndexedSeq[A]
}

final case class BooleanDomain() extends IndexedDomain[Boolean] {
  private val items = IndexedSeq(false, true)
  override def size: Int = items.size
  override def value(index: Int): Boolean = items(index)
  override def values: IndexedSeq[Boolean] = items
}

final case class StringDomain(items: IndexedSeq[String]) extends IndexedDomain[String] {
  override def size: Int = items.size
  override def value(index: Int): String = items(index)
  override def values: IndexedSeq[String] = items
}

final case class CategoricalDomain[A](items: IndexedSeq[A]) extends IndexedDomain[A] {
  override def size: Int = items.size
  override def value(index: Int): A = items(index)
  override def values: IndexedSeq[A] = items
}

final case class IndexDomain(size: Int) extends IndexedDomain[Int] {
  require(size > 0, s"IndexDomain size must be positive, got $size")
  override def value(index: Int): Int = index
  override def values: IndexedSeq[Int] = 0.until(size)
}

trait TensorValueDomain extends Domain[Tensor] {
  def shape: Seq[Int]
}

final case class TensorDomain(shape: Seq[Int]) extends TensorValueDomain

final case class ParameterTensorDomain(
                                        shape: Seq[Int],
                                        learnable: Boolean = true
                                      ) extends TensorValueDomain
