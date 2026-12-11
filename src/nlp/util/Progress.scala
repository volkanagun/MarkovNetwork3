package nlp.util

import java.io.PrintStream
import java.util.concurrent.{Executors, TimeUnit}

/** Shared progress sink for model I/O, counting and training. */
trait Progress extends AutoCloseable {
  def message(text: String): Unit = ()
  def start(phase: String, total: Long): Unit = ()
  def update(completed: Long, recentLoss: Double = Double.NaN): Unit = ()
  def finish(): Unit = ()
  override def close(): Unit = ()
}

object Progress {
  object Silent extends Progress

  /** Plain messages for callers that do not need a live console bar. */
  object Messages extends Progress {
    override def message(text: String): Unit = println(text)
    override def update(completed: Long, recentLoss: Double): Unit =
      println(s"[Progress] $completed sentences")
  }
}

/** One updating console line during counting/training; ordinary lines for model I/O. */
final class ConsoleProgress(console: PrintStream = System.out, refreshMillis: Long = 2000)
  extends Progress with Runnable {
  require(refreshMillis > 0, "Progress refresh interval must be positive")
  private final case class State(phase: String, completed: Long, total: Long, loss: Double, active: Boolean)
  @volatile private var state = State("", 0, 0, Double.NaN, false)
  private val started = System.nanoTime()
  private val timer = Executors.newSingleThreadScheduledExecutor()
  private var lineWidth = 0
  timer.scheduleAtFixedRate(this, refreshMillis, refreshMillis, TimeUnit.MILLISECONDS)

  override def start(phase: String, total: Long): Unit = {
    finish()
    state = State(phase, 0, total, Double.NaN, true)
    run()
  }

  override def update(completed: Long, recentLoss: Double): Unit = {
    val previous = state
    state = previous.copy(completed = completed,
      loss = if (recentLoss.isNaN) previous.loss else recentLoss)
  }

  override def message(text: String): Unit = {
    finish()
    console.synchronized {
      console.println(text)
      console.flush()
    }
  }

  private def render(current: State): Unit = {
    val fraction = if (current.total > 0) math.min(1.0, current.completed.toDouble / current.total) else 0.0
    val filled = (fraction * 30).toInt
    val bar = "=" * filled + " " * (30 - filled)
    val elapsed = (System.nanoTime() - started) / 1e9
    val loss = if (current.loss.isNaN) "--" else f"${current.loss}%.6f"
    val line = f"${current.phase}%-12s [$bar] ${fraction * 100}%5.1f%% sentences=${current.completed}%d/${current.total}%d elapsed=$elapsed%.1fs loss=$loss%-12s"
    console.print("\r" + line + " " * math.max(0, lineWidth - line.length))
    console.flush()
    lineWidth = line.length
  }

  override def run(): Unit = console.synchronized {
    val current = state
    if (current.active) render(current)
  }

  override def finish(): Unit = console.synchronized {
    val current = state
    if (current.active) {
      state = current.copy(active = false)
      render(current.copy(total = current.completed))
      console.println()
      console.flush()
      lineWidth = 0
    }
  }

  override def close(): Unit = {
    timer.shutdownNow()
    console.synchronized {
      val current = state
      if (current.active) {
        state = current.copy(active = false)
        render(current)
        console.println()
        console.flush()
      }
    }
  }
}
