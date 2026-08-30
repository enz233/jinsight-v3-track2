@echo off
REM EV-UAV training monitor (augment fine-tune) - refreshes every 10s. Ctrl+C to stop.
:loop
cls
wsl -d Ubuntu -- bash -c "pgrep -af 'python.*train\.py' | grep -v bash || echo '!! TRAIN ENDED'; echo '---'; tail -c 1500 ~/train_aug.log | tr '\r' '\n' | tail -30"
timeout /t 10 /nobreak >nul
goto loop
