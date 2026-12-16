@echo off
setlocal
cd /d "%~dp0"
set "BLENDER="
if exist "%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe" set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
if not defined BLENDER for /f "delims=" %%I in ('where blender.exe 2^>nul') do if not defined BLENDER set "BLENDER=%%I"
if not defined BLENDER set /p "BLENDER=Enter full path to blender.exe (without quotes): "
set "BLENDER=%BLENDER:"=%"
if not exist "%BLENDER%" (echo Blender executable not found.& pause & exit /b 1)
set "LOG=%TEMP%\CharacterKit_0.5.1_RC_%RANDOM%_%RANDOM%.log"
>"%LOG%" echo Character Kit actual Blender integration tests
"%BLENDER%" --version >>"%LOG%" 2>&1
for %%T in (blender_wizard_smoke.py blender_smoothing_smoke.py blender_smoke.py blender_face_smoke.py blender_volume_smoke.py blender_release_smoke.py blender_failure_smoke.py blender_maintenance_smoke.py blender_edit_recovery_smoke.py blender_clean_copy_keys_smoke.py blender_weight_seam_smoke.py blender_a_pose_smoke.py blender_performance_smoke.py blender_eye_pivot_smoke.py blender_body_chain_042_smoke.py blender_final_solver_smoke.py blender_solver_kernel_smoke.py blender_dense_solver_smoke.py blender_auto_detail_smoke.py blender_contour_detail_smoke.py blender_detail_link_smoke.py blender_adaptive_engine_smoke.py) do (
  echo Running %%T
  echo ==== %%T ====>>"%LOG%"
  "%BLENDER%" --background --factory-startup --python-exit-code 1 --python "%~dp0tests\%%T" >>"%LOG%" 2>&1
  if errorlevel 1 goto :fail
)
echo All integration scripts exited successfully.
echo Log: %LOG%
start "" notepad "%LOG%"
pause
exit /b 0
:fail
echo Integration test FAILED. See log: %LOG%
start "" notepad "%LOG%"
pause
exit /b 1
