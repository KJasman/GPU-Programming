.\build\bin\Debug\a1.exe

if (diff .\out\GPUoutput.txt .\out\CPUoutput.txt){
	Write-Output "Passed"
}else {
	Write-Output "Failed"
}