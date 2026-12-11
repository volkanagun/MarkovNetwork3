package crf.demo


import com.jcraft.jsch.{ChannelExec, ChannelSftp, HostKey, HostKeyRepository, JSch, SftpProgressMonitor, UserInfo}
import java.io.BufferedReader
import java.io.ByteArrayInputStream
import java.io.InputStreamReader
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}
import java.util.Base64

// Set this value to the shared SSH password before running. Keep the edited file private.

object DeployIgniteNodes {
  def main(args: Array[String]): Unit = {
    val sshPassword = "Ankara19231923*65"
    val sshUser = "User"
    val addresses = sys.env.getOrElse("GLOVE_IGNITE_ADDRESSES", "10.10.104.36:10800, 10.10.104.112:10800, 10.10.104.50:10800, 10.10.104.129:10800, 10.10.106.59:10800, 10.10.104.40:10800, " +
      "10.10.104.116:10800, 10.10.104.54:10800, 10.10.104.137:10800, 10.10.104.115:10800, 10.10.106.49:10800, 10.10.104.130:10800, 10.10.104.35:10800, " +
      "10.10.106.65:10800, 10.10.106.54:10800")

    val project = Paths.get(".").toAbsolutePath.normalize()
    val cluster = project.resolve("resources/cluster")
    val archive = project.resolve("target/ignite-windows-runtime.zip")
    val jar = cluster.resolve("work/glove-deployment/1.0.32/markovnetwork3-distributed.jar")
    val template = Files.readString(cluster.resolve("remote-start-ignite.ps1"))
    require(Files.isRegularFile(archive) && Files.isRegularFile(jar), "Build the runtime archive and deployment JAR first")

    val jsch = new JSch()
    val knownHosts = Paths.get(sys.props("user.home"), ".ssh", "known_hosts")
    require(Files.isRegularFile(knownHosts), s"Missing SSH known-hosts file: $knownHosts")
    jsch.setKnownHosts(knownHosts.toString)
    val storedKeys = jsch.getHostKeyRepository
    jsch.setHostKeyRepository(new HostKeyRepository {
      override def check(host: String, key: Array[Byte]): Int = storedKeys.check(host, key) match {
        case HostKeyRepository.NOT_INCLUDED =>
          storedKeys.add(new HostKey(host, key), null)
          println(s"Trusted and saved new SSH host key for $host")
          HostKeyRepository.OK
        case result => result
      }
      override def add(hostkey: HostKey, ui: UserInfo): Unit = storedKeys.add(hostkey, ui)
      override def remove(host: String, keyType: String): Unit = storedKeys.remove(host, keyType)
      override def remove(host: String, keyType: String, key: Array[Byte]): Unit = storedKeys.remove(host, keyType, key)
      override def getKnownHostsRepositoryID: String = storedKeys.getKnownHostsRepositoryID
      override def getHostKey: Array[HostKey] = storedKeys.getHostKey
      override def getHostKey(host: String, keyType: String): Array[HostKey] = storedKeys.getHostKey(host, keyType)
    })

    val failures = scala.collection.mutable.ArrayBuffer.empty[String]
    def upload(sftp: ChannelSftp, file: java.nio.file.Path, host: String): Unit = {
      val size = Files.size(file)
      val name = file.getFileName.toString
      println(s"[$host] Sending $name (${size / 1024 / 1024} MiB)")
      val monitor = new SftpProgressMonitor {
        private var sent = 0L
        private var nextPercent = 10
        override def init(op: Int, src: String, dest: String, max: Long): Unit = ()
        override def count(bytes: Long): Boolean = {
          sent += bytes
          val percent = if (size == 0) 100 else math.min(100, sent * 100 / size).toInt
          if (percent >= nextPercent) {
            println(s"[$host] $name: $percent% sent")
            nextPercent = (percent / 10 + 1) * 10
          }
          true
        }
        override def end(): Unit = println(s"[$host] $name: upload complete")
      }
      sftp.put(file.toString, name, monitor, ChannelSftp.OVERWRITE)
    }
    addresses.split(",").iterator.map(_.trim).filter(_.nonEmpty).map(_.split(":")(0)).toSeq.distinct.foreach { host =>
      var session: com.jcraft.jsch.Session = null
      try {
        println(s"Deploying $host")
        session = jsch.getSession(sshUser, host, 22)
        session.setPassword(sshPassword)
        session.setConfig("StrictHostKeyChecking", "yes")
        println(s"Connecting SSH to $host")
        session.connect(10000)
        val checkScript = s"""
          |$$ErrorActionPreference = 'Stop'
          |$$root = Join-Path $$env:USERPROFILE 'ignite-glove-1.0.32-8A21F9A8'
          |$$jar = Join-Path $$root 'markovnetwork3-distributed.jar'
          |$$java = Join-Path $$root 'jbr\\bin\\java.exe'
          |$$archive = Join-Path $$env:USERPROFILE 'ignite-windows-runtime.zip'
          |$$stagedJar = Join-Path $$env:USERPROFILE 'markovnetwork3-distributed.jar'
          |$$oldRoot = Join-Path $$env:USERPROFILE 'ignite-glove-1.0.31-8A21F9A8'
          |$$running = [bool](Get-NetTCPConnection -LocalAddress '$host' -LocalPort 3344 -State Listen -ErrorAction SilentlyContinue)
          |$$installed = (Test-Path $$java) -and (Test-Path $$jar) -and ((Get-FileHash $$jar -Algorithm SHA256).Hash -eq '489D8D63D34D9292CA2D997D2B52681C351EDDA29278E0733DE563893292702F')
          |if ($$running -and $$installed) { 'CURRENT_RUNNING' }
          |elseif ($$running) { 'PORT_OCCUPIED' }
          |elseif ($$installed) { 'CURRENT_INSTALLED' }
          |elseif ((Test-Path $$archive) -and (Test-Path $$stagedJar) -and ((Get-FileHash $$archive -Algorithm SHA256).Hash -eq '8A21F9A8A14A3CD15CCDC3E8019687758B59AE48EEBA9884D85BB3C693BDE07B') -and ((Get-FileHash $$stagedJar -Algorithm SHA256).Hash -eq '489D8D63D34D9292CA2D997D2B52681C351EDDA29278E0733DE563893292702F')) { 'CURRENT_STAGED' }
          |elseif ((Test-Path (Join-Path $$oldRoot 'jbr\\bin\\java.exe')) -and (Test-Path (Join-Path $$oldRoot 'lib')) -and (Test-Path (Join-Path $$oldRoot 'IgniteNode.java'))) { 'REUSE_RUNTIME' }
          |else { 'UPLOAD_REQUIRED' }
          |""".stripMargin
        val check = session.openChannel("exec").asInstanceOf[ChannelExec]
        val status = try {
          check.setCommand(s"powershell.exe -NoProfile -EncodedCommand ${Base64.getEncoder.encodeToString(checkScript.getBytes(StandardCharsets.UTF_16LE))}")
          val input = check.getInputStream
          check.connect(10000)
          val result = new String(input.readAllBytes(), StandardCharsets.UTF_8).trim
          while (!check.isClosed) Thread.sleep(100)
          if (check.getExitStatus != 0) throw new RuntimeException(s"remote status check failed: $result")
          result
        } finally check.disconnect()
        if (status.contains("CURRENT_RUNNING")) {
          println(s"[$host] Current node is already running; skipping upload and start")
        } else if (status.contains("PORT_OCCUPIED")) {
          throw new IllegalStateException("port 3344 is used by a node without the 1.0.32 runtime; stop or migrate that node first")
        } else {
          val currentPresent = status.contains("CURRENT_INSTALLED") || status.contains("CURRENT_STAGED")
          val sftp = session.openChannel("sftp").asInstanceOf[ChannelSftp]
          try {
            sftp.connect(10000)
            if (currentPresent) println(s"[$host] Current version already present; skipping runtime upload")
            else {
              println(s"[$host] Current version missing; uploading")
              if (!status.contains("REUSE_RUNTIME")) upload(sftp, archive, host)
              else println(s"[$host] Reusing existing remote Ignite runtime")
              upload(sftp, jar, host)
            }
            val remoteScript = template.replace("__NODE_ADDRESS__", host).replace("__NODE_NAME__", s"ignite-${host.replace('.', '-')}")
            sftp.put(new ByteArrayInputStream(remoteScript.getBytes(StandardCharsets.UTF_8)), "deploy-ignite-node.ps1")
            println(s"[$host] Sent startup control script")
          } finally sftp.disconnect()

        val exec = session.openChannel("exec").asInstanceOf[ChannelExec]
        try {
          println(s"Starting remote script on $host")
          val startCommand = "& (Join-Path $env:USERPROFILE 'deploy-ignite-node.ps1')"
          val startEncoded = Base64.getEncoder.encodeToString(startCommand.getBytes(StandardCharsets.UTF_16LE))
          exec.setCommand(s"powershell.exe -NoProfile -ExecutionPolicy Bypass -EncodedCommand $startEncoded")
          exec.setErrStream(System.out)
          val output = exec.getInputStream
          exec.connect(10000)
          val reader = new BufferedReader(new InputStreamReader(output, StandardCharsets.UTF_8))
          var line = reader.readLine()
          while (line != null) {
            println(s"[$host] $line")
            line = reader.readLine()
          }
          while (!exec.isClosed) Thread.sleep(100)
          if (exec.getExitStatus != 0) throw new RuntimeException(s"remote exit ${exec.getExitStatus}")
        } finally exec.disconnect()
        }
        println(s"SUCCESS $host")
      } catch {
        case e: Exception =>
          val message = s"FAILED $host: ${e.getClass.getSimpleName}: ${e.getMessage}"
          println(message)
          failures += message
      } finally if (session != null) session.disconnect()
    }
    if (failures.nonEmpty) {
      println(s"Deployment failed on ${failures.size} host(s):")
      failures.foreach(println)
      throw new IllegalStateException(s"Deployment failed on ${failures.size} host(s)")
    }

  }
}

