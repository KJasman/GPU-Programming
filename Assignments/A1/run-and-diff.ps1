.\build\bin\Debug\a1.exe
rm .\out\GPUoutput.txt 
rm .\out\CPUoutput.txt

if (diff .\out\GPUoutput.txt .\out\CPUoutput.txt){
	Write-Output "Passed"
}else {
	Write-Output "Failed"
}