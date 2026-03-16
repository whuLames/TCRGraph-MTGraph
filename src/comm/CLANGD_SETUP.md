# Clangd 配置说明

## 配置完成

已为 `comm` 目录下的 CUDA 文件配置了 clangd 支持，配置文件位于 `.clangd`。

## 使配置生效

**重要：** 修改 `.clangd` 配置后，需要重启 clangd 服务器才能生效。

### 在 VS Code/Cursor 中重启 clangd：

1. 按 `Ctrl+Shift+P` (或 `Cmd+Shift+P` on Mac) 打开命令面板
2. 输入并选择：`clangd: Restart language server`
3. 或者完全重启编辑器

### 验证配置是否生效：

- 打开任意 `.cu` 文件
- 将光标放在函数名或变量上
- 按 `F12` 或右键选择 "Go to Definition"
- 如果能够跳转，说明配置成功

## 配置说明

由于 clangd 对 CUDA 语法的支持有限，当前配置：

1. **禁用了大部分诊断**：避免大量误报错误
2. **将 .cu 文件视为 C++ 处理**：提供基本的代码跳转和补全
3. **定义了 CUDA 宏**：让 clangd 忽略 CUDA 特定关键字

## 功能支持

✅ **已支持：**
- 代码跳转（Go to Definition）
- 查找引用（Find References）
- 符号搜索
- 基本的代码补全

⚠️ **有限支持：**
- 静态分析（会有误报）
- CUDA 特定语法的理解

❌ **不支持：**
- CUDA kernel 语法的完整理解
- 设备端代码的准确分析

## 故障排除

如果仍然看到 "Too many errors"：

1. 确认已重启 clangd 服务器
2. 检查 CUDA 和 NCCL 路径是否正确（在 `.clangd` 中）
3. 尝试关闭并重新打开文件
4. 查看 clangd 输出日志（VS Code/Cursor 的输出面板）

## 自定义路径

如果 CUDA 或 NCCL 安装在非标准路径，请编辑 `.clangd` 文件中的包含路径。


