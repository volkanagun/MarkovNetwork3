package crf.tensor

trait Tensor {
  def shape: Seq[Int]
}

trait GpuTensor extends Tensor

trait TensorOps {

  def zeros(shape: Seq[Int]): Tensor
  def ones(shape: Seq[Int]): Tensor
  def randn(shape: Seq[Int]): Tensor
  def scalar(value: Double): Tensor
  def tensorDouble(values: Seq[Double], shape: Seq[Int]): Tensor
  def tensorLong(values: Seq[Int], shape: Seq[Int]): Tensor

  def addScalar(x: Tensor, v: Double): Tensor
  def mulScalar(x: Tensor, v: Double): Tensor
  def add(a: Tensor, b: Tensor): Tensor
  def sub(a: Tensor, b: Tensor): Tensor
  def mul(a: Tensor, b: Tensor): Tensor
  def div(a: Tensor, b: Tensor): Tensor
  def matmul(a: Tensor, b: Tensor): Tensor
  def neg(x: Tensor): Tensor
  def log(x: Tensor): Tensor
  def exp(x: Tensor): Tensor
  def abs(x: Tensor): Tensor
  def clampMin(x: Tensor, minValue: Double): Tensor

  def sum(x: Tensor, axis: Int): Tensor
  def sumAll(x: Tensor): Tensor
  def meanAll(x: Tensor): Tensor
  def max(x: Tensor, axis: Int): Tensor
  def maxAll(x: Tensor): Tensor
  def argmax(x: Tensor, axis: Int): Tensor
  def logSumExp(x: Tensor, axis: Int): Tensor
  def softmax(x: Tensor, axis: Int): Tensor
  def unsqueeze(x: Tensor, axis: Int): Tensor
  def squeeze(x: Tensor, axis: Int): Tensor
  def reshape(x: Tensor, shape: Seq[Int]): Tensor
  def permute(x: Tensor, axes: Seq[Int]): Tensor

  def slice(x: Tensor, axis: Int, start: Int, end: Int): Tensor
  def gatherLastDim(tensor: Tensor, index: Tensor): Tensor
  def indexSelect(x: Tensor, axis: Int, index: Tensor): Tensor

  /** Gather from [K,K] using row/col index tensors [B,T] and [B,T] -> [B,T]. */
  def gather2D(matrix: Tensor, rowIndex: Tensor, colIndex: Tensor): Tensor

  /** Gather from [B,K] using index [B] -> [B]. */
  def gatherBatchLastDim(tensor: Tensor, index: Tensor): Tensor

  /** Create index tensor [0,1,2,...,n-1]. */
  def arange(n: Int): Tensor

  /** Cast/int helpers if your backend distinguishes dtypes. */
  def toLong(x: Tensor): Tensor

  /** Stack tensors along a new axis. */
  def stack(xs: Seq[Tensor], axis: Int): Tensor

  /** Concatenate along existing axis. */
  def concat(xs: Seq[Tensor], axis: Int): Tensor

  def einsum(equation: String, tensors: Seq[Tensor]): Tensor
  def detach(x: Tensor): Tensor
  def backward(x: Tensor): Unit
  def itemDouble(x: Tensor): Double
  def itemLong(x: Tensor): Long
  def toDoubleSeq(x: Tensor): Seq[Double]
  def oneHot(index: Int, size: Int): Tensor
  def deviceName: String
}

trait ParameterTensor {
  def value: Tensor
  def grad: Option[Tensor]

  def zeroGrad(): Unit
  def update(stepSize: Double): Unit
}
