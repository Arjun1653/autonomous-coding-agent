$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut("C:\Users\Arjun\Desktop\Coding Agent.lnk")
$s.TargetPath = "C:\Users\Arjun\AppData\Local\Programs\Python\Python311\pythonw.exe"
$s.Arguments = "C:\Users\Arjun\Live_O1\launch_agent.pyw"
$s.WorkingDirectory = "C:\Users\Arjun\Live_O1"
$s.Description = "Launch Autonomous Coding Agent"
$s.Save()
Write-Host "Shortcut created on Desktop"
