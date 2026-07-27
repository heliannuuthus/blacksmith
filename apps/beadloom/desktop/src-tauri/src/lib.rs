use serde_json::{json, Value};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

fn blacksmith_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(4)
        .expect("src-tauri must stay inside blacksmith/apps/beadloom/desktop")
        .to_path_buf()
}

fn python_command(root: &Path) -> String {
    if let Ok(configured) = env::var("BEADLOOM_PYTHON") {
        if !configured.trim().is_empty() {
            return configured;
        }
    }
    let workspace_python = root.join(".venv/bin/python");
    if workspace_python.is_file() {
        return workspace_python.to_string_lossy().into_owned();
    }
    "python3".to_owned()
}

struct WorkerProcess {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl WorkerProcess {
    fn start() -> Result<Self, String> {
        let root = blacksmith_root();
        let python_path = root.join("apps/beadloom/src");
        let mut child = Command::new(python_command(&root))
            .args(["-m", "beadloom.desktop_worker"])
            .current_dir(&root)
            .env("PYTHONPATH", python_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("无法启动 Beadloom 图像工作进程：{error}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "图像工作进程没有标准输入".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "图像工作进程没有标准输出".to_owned())?;
        Ok(Self {
            _child: child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn call(&mut self, request: &Value) -> Result<Value, String> {
        serde_json::to_writer(&mut self.stdin, request)
            .map_err(|error| format!("无法编码图像请求：{error}"))?;
        self.stdin
            .write_all(b"\n")
            .and_then(|()| self.stdin.flush())
            .map_err(|error| format!("无法发送图像请求：{error}"))?;

        loop {
            let mut line = String::new();
            let read = self
                .stdout
                .read_line(&mut line)
                .map_err(|error| format!("无法读取图像工作进程结果：{error}"))?;
            if read == 0 {
                return Err("图像工作进程提前退出".to_owned());
            }
            if let Ok(response) = serde_json::from_str::<Value>(&line) {
                if response.get("ok").is_some() {
                    return Ok(response);
                }
            }
        }
    }
}

#[derive(Default)]
struct WorkerState {
    process: Mutex<Option<WorkerProcess>>,
}

impl WorkerState {
    fn call(&self, request: Value) -> Result<Value, String> {
        let mut process = self
            .process
            .lock()
            .map_err(|_| "图像工作进程锁已损坏".to_owned())?;
        if process.is_none() {
            *process = Some(WorkerProcess::start()?);
        }
        let result = process
            .as_mut()
            .expect("worker process was initialized")
            .call(&request);
        if result.is_err() {
            *process = None;
        }
        result
    }
}

#[tauri::command]
async fn worker_call(
    state: tauri::State<'_, Arc<WorkerState>>,
    request: Value,
) -> Result<Value, String> {
    let state = Arc::clone(state.inner());
    tauri::async_runtime::spawn_blocking(move || state.call(request))
        .await
        .map_err(|error| format!("图像任务被中断：{error}"))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(Arc::new(WorkerState::default()))
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![worker_call])
        .run(tauri::generate_context!())
        .unwrap_or_else(|error| {
            eprintln!(
                "{}",
                json!({"error": format!("Beadloom 桌面窗口启动失败：{error}")})
            )
        });
}
