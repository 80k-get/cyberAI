from dataclasses import dataclass
import json
from typing import Any, Literal, AsyncGenerator
import asyncio  # asyncio 异步运行库
from pydantic import BaseModel
from pydantic_ai import DeferredToolResults, RunContext, UsageLimits, RunUsage, UsageLimitExceeded  # 延迟工具结果，Agent Tool 调用上下文，Token/Tool 调用限制，当前运行使用量统计，超出限制异常
from deadend_agent.agents import (
    SupervisorAgent, SupervisorOutput,   # 主控/调度 Agent
    RequesterAgent,                      # HTTP/Web 请求 Agent
    ShellAgent,                          # Shell 命令执行 Agent
    PythonInterpreterAgent, AgentOutput, # Python 执行 Agent
    WebAppAnalyzerAgent,                 # Web 应用分析 Agent
    MemoryAgent,                         # 长期记忆 Agent
)
from deadend_agent.agents.components.planner import TaskNode                                    # 每个 TaskNode 表示一个待执行任务
from deadend_agent.agents.components.validation_strategies import ValidationGate, ValidationInput   # Validation 验证系统（任务完成验证器，验证输入结构）
from deadend_agent.agents.reporter import ReporterAgent                                          #  用于最终报告生成
from deadend_agent.context import ContextEngine                                                  #  全局上下文引擎，存储整个系统运行过程中的知识、日志、事实
from deadend_agent.config.settings import ModelSpec                                             #   用于指定使用的 LLM 模型
from deadend_agent.tools.avfs.write import write_text                                           #   AVFS 虚拟文件系统写入工具，向 memory workspace 写入内容
from deadend_agent.utils.structures import MemoryWorkspaceDeps, WebappreconDeps, RequesterDeps, ShellDeps   # 各种依赖结构定义


class LogEvent(BaseModel):
    """Event representing a log message during execution."""                                        
    type: Literal["log"] = "log"                                                                   # 固定事件类型
    message: str                                                                                 # 日志消息内容


class ResultEvent(BaseModel):
    """Event representing the final execution result."""
    type: Literal["result"] = "result"
    confidence_score: float
    context: dict[str, Any]


class ValidationStopEvent(BaseModel):                                                           #   整个执行流的终止信号
    """Event emitted when validation confirms the root objective is solved."""

    type: Literal["validation_stop"] = "validation_stop"
    validation_token: str = ""                                                                  # 用于验证唯一性
    confidence_score: float
    critique: str = ""                                                                          # Validator 的分析意见
    reporter_output: str = ""

# Union type for all possible executor events   所有可能的事件联合类型
ExecutorEvent = LogEvent | ResultEvent | ValidationStopEvent

#将长期记忆内容转换为 Prompt 前缀;用途：将历史知识转化成下游agent 
def _memory_prompt_prefix(memory_context: str) -> str:
    """Render persistent memory context as a prompt prefix for downstream agents."""
    if not memory_context.strip():
        return ""
    return f"## Persistent Memory Context\n{memory_context.strip()}\n\n"

# 构建 Memory Summary
def _build_memory_summary(agent_name: str, task: str, output: AgentOutput) -> str:              
    """将 AgentOutput 转换为结构化 Memory,最终写入memory workspace,用于长期记忆."""
    summary = output.detailed_summary.strip() or "None"
    proofs = output.proofs.strip() or "None"
    thoughts = output.thoughts.strip() or "None"
    return (
        "## Task Summary\n"
        f"- Agent: {agent_name}\n"
        f"- Task: {task.strip()}\n"
        f"- Confidence: {output.confidence_score:.2f}\n"
        f"- Summary: {summary}\n"
        f"- Proofs: {proofs}\n"
        f"- Thoughts: {thoughts}\n\n"
    )

# 格式化 Tool 结果给 Supervisor
def _format_tool_result_for_supervisor(agent_name: str, output: Any) -> str:
    """将 Agent/Tool 输出格式化为统一结构，Supervisor 会读取这个结果继续推理，用途：统一 observation protocol"""
    if isinstance(output, AgentOutput):
        return (
            f"{agent_name} agent result\n"
            f"confidence_score: {output.confidence_score:.2f}\n"
            f"detailed_summary:\n{output.detailed_summary or 'None'}\n\n"
            f"proofs:\n{output.proofs or 'None'}\n\n"
            f"thoughts:\n{output.thoughts or 'None'}"
        )

    if isinstance(output, BaseModel):
        return (
            f"{agent_name} agent result\n"
            f"{json.dumps(output.model_dump(), indent=2, ensure_ascii=False)}"
        )

    return f"{agent_name} agent result\n{str(output)}"


# Supervisor 依赖容器
@dataclass
class SupervisorDeps:
    """Supervisor 运行时依赖容器"""
    requester_agent: RequesterAgent | None
    requester_deps: RequesterDeps | None
    shell_agent: ShellAgent | None
    shell_deps: ShellDeps | None
    python_interpreter_agent: PythonInterpreterAgent
    webapp_analyzer_agent: WebAppAnalyzerAgent
    memory_agent: MemoryAgent
    memory_deps: MemoryWorkspaceDeps
    session_id: str
    message_history: list | None
    usage_limits: UsageLimits
    deferred_tool_results: DeferredToolResults | None
    memory_context: str = ""
    auth_session_key: str = ""
    context: ContextEngine | None = None  # Context engine for storing agent outputs

class AgentExecutor:
    """Agent 执行器（系统核心调度器），它负责创建所有 Agent\给 Supervisor 提供 Tool 能力\管理 Context\管理 Memory
    执行 Validation\输出 Reporter\流式返回执行结果
    """
    def __init__(
        self,
        context: ContextEngine,
        model: ModelSpec,
        available_agents: dict[str, str] | None = None,
        agent_factory: Any | None = None,                       # 自定义 Agent 工厂，可动态创建 Agent
        requires_approval: bool = False,                        # 是否需要人工审批
        session_id: str | None = None,
        validation_gate: ValidationGate | None = None,          ## 用于判断任务是否真正完成
        reporter: ReporterAgent | None = None,
    ) -> None:
        """Initialize the AgentExecutor.
        
        Args:
            model: Optional AI model for creating specialized agents
            available_agents: Optional dictionary mapping agent names to descriptions
            agent_factory: Optional callback function(agent_name: str, context: dict) -> AgentRunner
            for custom agent creation. If provided, this takes precedence over 
                built-in agent creation.
        """
        self.model = model
        self.available_agents = available_agents or {}
        self.agent_factory = agent_factory
        self.requires_approval = requires_approval
        self.context = context
        self.session_id = session_id
        self.validation_gate = validation_gate
        self.reporter = reporter
        self.memory_context = ""
        self.auth_session_key = ""

        self.supervisor = SupervisorAgent(
            model=self.model,
            deps_type=None,
            tools=[],
            available_agents=self.available_agents
        )

        self.requester_deps: RequesterDeps | None = None
        self.shell_deps: ShellDeps | None = None
        self.webapprecon_deps: WebappreconDeps | None = None

    # 注册 Agent 依赖
    def set_dependencies(
        self,
        requester_deps: RequesterDeps | None = None,
        shell_deps: ShellDeps | None = None,
        webapprecon_deps: WebappreconDeps | None = None,
    ) -> None:
        """注册下游 Agent 的依赖容器."""
        if requester_deps is not None:
            self.requester_deps = requester_deps
        if shell_deps is not None:
            self.shell_deps = shell_deps
        if webapprecon_deps is not None:
            self.webapprecon_deps = webapprecon_deps

    # 设置长期 Memory Context
    def set_memory_context(self, memory_context: str) -> None:
        """Register startup memory context for downstream agents."""
        self.memory_context = memory_context
    
    # 设置 Python 沙盒认证 Session Key
    def set_auth_session_key(self, auth_session_key: str) -> None:
        """Register the auth storage session key used by the python interpreter agent."""
        self.auth_session_key = auth_session_key

    # 构建 ValidationInput
    def _build_validation_input(
        self,
        confidence_score: float,
        result_context: dict[str, Any],
    ) -> ValidationInput:
        """将 Supervisor 的输出，转换为 ValidationInput，ValidationGate 会读取这个结构"""
        return ValidationInput(
            task_achieved=result_context.get("task_achieved", False),               # 当前任务是否完成
            detailed_summary=result_context.get("detailed_summary", ""),            # 详细总结
            proofs=result_context.get("proofs", ""),                                # Proofs
            confidence_score=confidence_score,                                      # 当前置信度
            latest_response=str(result_context.get("supervisor_response", result_context.get("last_output", ""))),          # 最新 Supervisor 回复
            subagent_log=result_context.get("log", ""),                             # Sub-Agent 执行日志
            supervisor_history=result_context.get("supervisor_history", ""),        # Supervisor 历史上下文
        )

    # 构建 Validation Context
    def _build_validation_context(
        self,
        validation_input: ValidationInput,
        max_tokens: int,
    ) -> str:
        """构建 Validator / Reporter 使用的上下文，将当前系统所有关键信息融合成，一个大 Prompt"""
        unified_context = self.context.get_unified_context(max_tokens=max_tokens)           # 从 ContextEngine 获取统一上下文
        sections = [unified_context]                                                        # sections 用于拼接最终 Prompt

        # 添加最新 Supervisor 回复
        latest_supervisor_response = validation_input.latest_response.strip()
        if latest_supervisor_response:
            sections.append(
                "## Latest Supervisor Response\n"
                f"{latest_supervisor_response}"
            )

        # 添加最新 Sub-Agent Log
        latest_subagent_log = validation_input.subagent_log.strip()
        if latest_subagent_log:
            sections.append(
                "## Latest Subagent Execution Log\n"
                f"{latest_subagent_log}"
            )

        # 添加 Supervisor 历史上下文
        supervisor_history = validation_input.supervisor_history.strip()
        if supervisor_history:
            sections.append(
                "## Supervisor Input Context\n"
                f"{supervisor_history}"
            )
        # 拼接所有 section
        return "\n\n".join(section for section in sections if section.strip())

    # 在 Validation Stop 前记录最终结果
    def _record_supervisor_result_for_validation_stop(
        self,
        task: str,
        validation_input: ValidationInput,
    ) -> None:
        """当 Validation 判定,目标已完成,在退出前将最终结果写入context"""
        if validation_input.detailed_summary:
            self.context.add_agent_response(
                f"[Supervisor] {validation_input.detailed_summary}",
                skip_structured=False,
            )

        if validation_input.proofs:
            self.context.add_discovered_fact(
                source_task=task,                           # source_task=task,
                category="proof",                           # 分类
                key=f"proof_{task[:30]}",
                value=validation_input.proofs,
                confidence=validation_input.confidence_score,       # 置信度
                actionable=not validation_input.task_achieved,      # 是否可继续执行
            )

        # 写入结构化日志
        status_str = "ACHIEVED" if validation_input.task_achieved else "IN PROGRESS"            # 构建状态字符串
        self.context.structured.append_to_log(                                                  # 写入日志
            f"[Supervisor] Task: {status_str} | Confidence: {validation_input.confidence_score:.2f}"
        )

    # 执行 Validation 与最终 Report
    async def _run_validation_and_report(
        self,
        validation_input: ValidationInput,
        validation_context: str,
        report_context: str,
    ) -> ValidationStopEvent | None:
        """执行：1. Goal Validation\2. Final Report 生成,这是整个执行流中的：最终完成检测阶段
            本函数作用： 判断根目标是否真正完成,if完成生成最终报告，返回ValidationStopEvent，通知系统停止执行
        """
        if self.validation_gate is None or self.reporter is None:
            return None
        if not self.context.final_goal:
            return None

        verdict = await self.validation_gate.check(
            output=validation_input,
            root_goal=self.context.final_goal,
            context=validation_context,
        )
        if not verdict.stop:
            return None

        reporter_output = await self.reporter.summarize_and_write(
            root_goal=self.context.final_goal,
            verdict=verdict,
            context=report_context,
            session_id=str(self.session_id),
        )
        return ValidationStopEvent(
            validation_token=verdict.token,
            confidence_score=verdict.confidence,
            critique=verdict.critique,
            reporter_output=reporter_output,
        )

    # 刷新当前任务的 Memory Context
    async def _refresh_memory_context_for_task(self, task_query: str) -> str:
        """在 Supervisor 执行前：动态检索与当前任务相关的长期记忆
            用途：从 memory workspace 中读取历史记忆\使用 MemoryAgent 自动分析\提取与当前任务相关的信息\注入到 memory_context\
            后续所有 Agent 都能获得这些记忆
        """
        memory_workspace_root = (
            self.requester_deps.memory_workspace_root
            if self.requester_deps is not None
            else (self.shell_deps.memory_workspace_root if self.shell_deps is not None else None)
        )
        if memory_workspace_root is None or self.session_id is None:
            self.memory_context = ""
            return self.memory_context

        # 创建MemoryAgent:专门用于检索、写入、分析
        memory_agent = MemoryAgent(
            model=self.model,
            deps_type=MemoryWorkspaceDeps,              # 指定依赖类型
        )
        memory_deps = MemoryWorkspaceDeps(
            session_id=self.session_id,
            memory_workspace_root=memory_workspace_root,
        )
        # 执行 Memory Retrieval，不是直接代码读取文件，而是让LLM自己去分析Memory Workspace
        result = await memory_agent.run(
            prompt=(
                f"Current task:\n{task_query}\n\n"                                                           # 当前任务
                "Inspect the persistent memory workspace using AVFS tools with workspace=\"memory\". "       # 使用 AVFS 工具分析 memory workspace
                "Return only a concise task-relevant memory summary as plain text for the supervisor. "
                "If memory is empty or not useful for this task, return a short plain-text statement saying that no relevant persisted memory is available."
            ),
            deps=memory_deps,                                               # MemoryAgent 依赖
            message_history=[],                                             # 不传入历史消息\保持 Retrieval 纯净
            usage=RunUsage(),
            usage_limits=UsageLimits(request_limit=None, tool_calls_limit=None),
            deferred_tool_results=None,                                     
        )

        # 获取 MemoryAgent 输出
        output = getattr(result, "output", None)
        self.memory_context = str(output).strip() if output is not None else ""
        # 同步更新 ShellAgent Memory
        if self.shell_deps is not None:
            self.shell_deps.memory_context = self.memory_context
        if self.requester_deps is not None:
            self.requester_deps.memory_context = self.memory_context
        if self.webapprecon_deps is not None:
            self.webapprecon_deps.memory_context = self.memory_context
        return self.memory_context

    # 执行 Supervisor Runtime
    async def execute_supervisor(
        self,
        task_node: TaskNode,
        agent_context: str = "",
        usage: RunUsage = RunUsage(),
        usage_limits: UsageLimits = UsageLimits(request_limit=None, tool_calls_limit=None),
        deferred_tool_results: DeferredToolResults | None = None,
        message_history: list | None = None
    ) -> AsyncGenerator[ExecutorEvent, None]:
        """使用 Supervisor Pattern 执行任务,Supervisor 不直接执行任务,动态调用各种 Agent Tool
        此方法实例化所有通用智能体，并通过使用 RunContext 的智能体委托模式将它们作为工具提供给路由智能体，使路由器能够按需直接调用专业智能体。
        执行流程：
        实例化所有通用智能体（requester、shell、python_interpreter）
        创建一个主管依赖项数据类，保存所有智能体及其依赖项
        使用 RunContext 创建委托给智能体的工具函数
        使用路由器执行任务，路由器现在可以直接调用智能体
        参数：
        task_node: 包含待执行任务的 TaskNode
        agent_context: 智能体的额外上下文
        usage: 用量追踪对象
        usage_limits: 令牌用量限制
        deferred_tool_results: 可选的先前运行产生的延迟工具结果
        message_history: 用于上下文的先前对话消息
        生成：
        用于流式更新的 LogEvent 实例。
        最终事件要么是用于继续执行的 ResultEvent，
        要么是根任务已解决时的 ValidationStopEvent。
        """

        context: dict[str, Any] = {"log": ""}
        confidence_score: float | None = None

        def emit(message: str) -> LogEvent:
            """向 context 日志追加内容，并返回流式事件对象"""
            context["log"] += f"\n{message}"
            return LogEvent(message=message)

        # Runtime 主执行开始
        try:
            # 执行前从Memory Workspace 中，检索与当前任务相关的长期记忆
            await self._refresh_memory_context_for_task(task_node.task)
            yield emit(f"Current task: {task_node.task}\n")                 #向外部实时输出当前任务
            # 初始化 RequesterAgent，负责http请求、API测试、web探测
            requester_agent = RequesterAgent(
                model=self.model,
                deps_type=RequesterDeps,
                target_information=self.context.target,
                requires_approval=self.requires_approval
            ) if self.requester_deps is not None else None
            # 初始化 ShellAgent，负责：Linux 命令、nmap、ffuf、nuclei、子进程执行
            shell_agent = ShellAgent(
                model=self.model,
                deps_type=WebappreconDeps,
                target_information=self.context.target,
                requires_approval=self.requires_approval,
            ) if self.shell_deps is not None else None
            #初始化 Python Interpreter Agent，负责：Python 动态执行、数据分析、Payload 构造、自动化脚本
            python_interpreter_agent = PythonInterpreterAgent(
                model=self.model,
                deps_type=MemoryWorkspaceDeps,
            )

            # WebApp Analyzer  Agent，负责：Web 指纹识别、路由分析、api结构分析 
            webapp_analyzer_agent = WebAppAnalyzerAgent(
                model=self.model,
                deps_type=RequesterDeps,

            )
            #构建 Memory Deps，给memory agent 使用，包含 session_id、memory_workspace_root、memory_context
            memory_deps = MemoryWorkspaceDeps(
                session_id=self.session_id or "",
                memory_workspace_root=(
                    self.requester_deps.memory_workspace_root
                    if self.requester_deps is not None
                    else (self.shell_deps.memory_workspace_root if self.shell_deps is not None else None)
                ),
                memory_context=self.memory_context,
            )
            memory_agent = MemoryAgent(
                model=self.model,
                deps_type=MemoryWorkspaceDeps,
            )

            # 构建 SupervisorDeps,本质：Supervisor 的全局运行时容器
            supervisor_deps = SupervisorDeps(
                # 子 Agent
                requester_agent=requester_agent,
                requester_deps=self.requester_deps,
                shell_agent=shell_agent,
                shell_deps=self.shell_deps,
                python_interpreter_agent=python_interpreter_agent,
                webapp_analyzer_agent=webapp_analyzer_agent,
                memory_agent=memory_agent,
                #agent 依赖
                memory_deps=memory_deps,
                # Runtime 信息
                session_id=self.session_id or "",
                message_history=message_history,
                # Usage 控制
                usage_limits=usage_limits,
                deferred_tool_results=deferred_tool_results,
                # Memory
                memory_context=self.memory_context,
                # Python Session Key
                auth_session_key=self.auth_session_key,
                context=self.context  # Pass context for storing agent outputs
            )

            # 创建 SupervisorAgent类，只负责：任务拆解、agent调度、tool routing
            supervisor = SupervisorAgent(
                model=self.model,
                deps_type=SupervisorDeps,
                tools=[],
                available_agents=self.available_agents
            )     
            # Build list of tools for router

            # Agent Output 入库函数,负责：把 Agent 结果写入长期上下文、供后续 Agent 推理
            def _add_agent_output_to_context(
                task: str,
                context: ContextEngine | None,
                agent_name: str,
                output: AgentOutput
            ) -> None:
                """Add agent output to context for future reference.

                IMPORTANT: No truncation - full content is preserved for supervisor.
                """
                if context is None:
                    return

                output_dict = output.model_dump()

                # 提取核心字段
                detailed_summary = output_dict.get("detailed_summary", "")
                proofs = output_dict.get("proofs", "")
                confidence_score = output_dict.get("confidence_score", 0.5)
                thoughts = output_dict.get("thoughts", "")

                # 写入发现事实
                if detailed_summary:
                    context.add_discovered_fact(
                        source_task=task,                   # 信息来源任务
                        category="agent_result",            # 信息分类为 agent_result
                        key=f"{agent_name}_summary",        # 信息键名，例如 xxx_summary
                        value=detailed_summary,             # 信息内容
                        confidence=confidence_score,        # 置信度分数
                        actionable=True                     # 标记为可执行/可用信息
                    )

                # # 写入 Proof
                if proofs:
                    context.add_discovered_fact(
                        source_task=task,
                        category="agent_proofs",
                        key=f"{agent_name}_proofs",
                        value=proofs,
                        confidence=confidence_score,
                        actionable=True
                    )

                # 写入思维链
                if thoughts:
                    context.add_thought(
                        agent_name=agent_name,              # 产生该思考的 agent 名称
                        thought=thoughts,                   # 具体思考内容
                        summary="",                         # summary 为空，交由 context 自动生成摘要
                    )

                # 保存完整 Agent 响应
                full_response = f"[{agent_name}]\nSummary: {detailed_summary}\nProofs: {proofs}\nThoughts: {thoughts}"      # 组装 agent 的完整输出内容（字符串拼接）
                context.add_agent_response(
                    full_response,                          # 完整文本内容
                    agent_name=agent_name,                  # agent 名称
                    skip_structured=False                   # 是否跳过结构化处理（False 表示不跳过，要做结构化解析）
                )

            def _persist_agent_summary(agent_name: str, task: str, output: AgentOutput) -> None:
                """把 Agent 摘要永久写入 Memory Workspace"""
                write_text(
                    f"summaries/{agent_name}.md",
                    _build_memory_summary(agent_name, task, output),
                    session_id=self.session_id,
                    workspace="memory",
                    append=True,
                )

            # 注册 Tool:call_requester_agent,关键： Supervisor 通过 Tool Calling,动态调用 Agent
            @supervisor.agent.tool
            async def call_requester_agent(ctx: RunContext[SupervisorDeps], prompt: str) -> str:
                """Call the requester agent to perform HTTP request testing."""
                if ctx.deps.requester_agent is None or ctx.deps.requester_deps is None:              # 检查依赖
                    return "Requester agent dependencies not configured."
                memory_prefix = _memory_prompt_prefix(ctx.deps.memory_context)                          # 把长期记忆注入 Prompt
                # 执行 Agent
                result = await ctx.deps.requester_agent.run(
                    f"{memory_prefix}{prompt}",                                                     # Prompt + Memory
                    deps=ctx.deps.requester_deps,                                                   # 上下文历史
                    message_history=ctx.deps.message_history,
                    usage=ctx.usage,                                                                # Token Usage
                    usage_limits=ctx.deps.usage_limits,
                    deferred_tool_results=ctx.deps.deferred_tool_results
                )
                if hasattr(result, 'output') and isinstance(result.output, AgentOutput):            # 如果返回标准 AgentOutput
                    # 写入上下文
                    _add_agent_output_to_context(
                        task=task_node.task,
                        context=ctx.deps.context,
                        agent_name="requester",
                        output=result.output
                    )
                    _persist_agent_summary("requester", prompt, result.output)                      # 写入长期记忆
                    result_str = _format_tool_result_for_supervisor("requester", result.output)     # 格式化给 Supervisor
                else:
                    result_output = result.output if hasattr(result, "output") else result          # 如果不是标准 AgentOutput，直接取 output 或原 result
                    result_str = _format_tool_result_for_supervisor("requester", result_output)
                emit(f"[requester] prompt={prompt[:200]} | result={result_str[:300]}")              # 实时日志输出  （截断显示，避免过长）
                return result_str

            # 注册tool，shell_agent 会被 Supervisor 动态调用
            @supervisor.agent.tool
            async def call_shell_agent(ctx: RunContext[SupervisorDeps], prompt: str) -> str:        # 让 Supervisor 拥有 Linux / Recon / 命令执行能力
                """调用 ShellAgent 执行系统命令"""
                 # 检查 shell agent 是否已初始化
                if ctx.deps.shell_agent is None or ctx.deps.shell_deps is None:
                    return "Shell agent dependencies not configured."
                memory_prefix = _memory_prompt_prefix(ctx.deps.memory_context)                      # 构建 Memory Prompt Prefix，将长期记忆注入 Prompt
                result = await ctx.deps.shell_agent.run(
                    f"{memory_prefix}{prompt}",
                    deps=ctx.deps.shell_deps,
                    message_history=ctx.deps.message_history,
                    usage=ctx.usage,
                    usage_limits=ctx.deps.usage_limits,
                    deferred_tool_results=ctx.deps.deferred_tool_results
                )
                if hasattr(result, 'output') and isinstance(result.output, AgentOutput):
                    _add_agent_output_to_context(
                        task=task_node.task,
                        context=ctx.deps.context,
                        agent_name="shell",
                        output=result.output
                    )
                    _persist_agent_summary("shell", prompt, result.output)
                    result_str = _format_tool_result_for_supervisor("shell", result.output)
                else:
                    result_output = result.output if hasattr(result, "output") else result
                    result_str = _format_tool_result_for_supervisor("shell", result_output)
                emit(f"[shell] prompt={prompt[:200]} | result={result_str[:300]}")
                return result_str
            
            # 注册一个 supervisor 可调用的工具函数（调用 webapp analyzer agent）
            @supervisor.agent.tool
            async def call_webapp_analyzer_agent(ctx: RunContext[SupervisorDeps], prompt: str) -> str:
                """调用 webapp analyzer agent，用于分析 Web 应用结构和行为"""
                memory_prefix = _memory_prompt_prefix(ctx.deps.memory_context)                      # 构造记忆前缀（把历史 memory context 拼到 prompt 前）
                 # 调用 webapp_analyzer_agent 执行分析任务
                result = await ctx.deps.webapp_analyzer_agent.run(                                  
                    f"{memory_prefix}{prompt}",                                                     # 合并记忆 + 当前输入
                    deps=ctx.deps.requester_deps,                                                   # 依赖上下文      
                    message_history=ctx.deps.message_history,                                       # 历史消息
                    usage=ctx.usage,                                                                # token 使用统计
                    usage_limits=ctx.deps.usage_limits,                                             # 使用限制控制          
                    deferred_tool_results=ctx.deps.deferred_tool_results                            # 延迟工具结果（如果有的话）
                )
                result_output = result.output if hasattr(result, "output") else result               # 取出 agent 输出内容（兼容 result 结构不一致情况）
                result_str = _format_tool_result_for_supervisor("webapp_analyzer", result_output)    # 格式化成 supervisor 可读的输出
                emit(f"[webapp_analyzer] prompt={prompt[:200]} | result={result_str[:300]}")         # 输出实时日志（截断显示）
                return result_str

            @supervisor.agent.tool
            async def call_python_interpreter_agent(ctx: RunContext[SupervisorDeps], prompt: str) -> str:
                """调用 Python interpreter agent，用于执行 Python 脚本"""
                memory_prefix = _memory_prompt_prefix(ctx.deps.memory_context)
                result = await ctx.deps.python_interpreter_agent.run(
                    f"{memory_prefix}{prompt}",
                    deps=ctx.deps.memory_deps,
                    session_key=ctx.deps.auth_session_key,                                             # 会话 key
                    message_history=ctx.deps.message_history,
                    usage=ctx.usage,
                    usage_limits=ctx.deps.usage_limits,
                    deferred_tool_results=ctx.deps.deferred_tool_results
                )
                if hasattr(result, 'output') and isinstance(result.output, AgentOutput):
                    _add_agent_output_to_context(
                        task=task_node.task,
                        context=ctx.deps.context,
                        agent_name="python_interpreter",
                        output=result.output
                    )
                    _persist_agent_summary("python_interpreter", prompt, result.output)                 # 持久化保存总结（长期记忆）
                    result_str = _format_tool_result_for_supervisor("python_interpreter", result.output)
                else:
                    result_output = result.output if hasattr(result, "output") else result
                    result_str = _format_tool_result_for_supervisor("python_interpreter", result_output)
                emit(f"[python_interpreter] prompt={prompt[:200]} | result={result_str[:300]}")
                return result_str

            # 调用 memory agent，用于检查或更新长期记忆
            @supervisor.agent.tool
            async def call_memory_agent(ctx: RunContext[SupervisorDeps], prompt: str) -> str:
                """调用 memory agent，用于读取或更新持久化笔记"""
                 # 执行 memory agent
                result = await ctx.deps.memory_agent.run(
                    prompt,
                    deps=ctx.deps.memory_deps,                      # memory 依赖
                    message_history=ctx.deps.message_history,
                    usage=ctx.usage,
                    usage_limits=ctx.deps.usage_limits,
                    deferred_tool_results=ctx.deps.deferred_tool_results,
                )
                if not hasattr(result, "output"):
                    return str(result)
                output = result.output
                if isinstance(output, BaseModel):
                    return str(output.model_dump())
                return str(output)

            # 构造 supervisor 输入 prompt
            supervisor_prompt = f"Your task is : {task_node.task}\n"                    #构造 supervisor 输入 prompt
            if supervisor_deps.memory_context:
                supervisor_prompt += f"## Persistent Memory Context:\n{supervisor_deps.memory_context}\n"
            if agent_context:
                supervisor_prompt += f"## Traces: \n{agent_context}\n"

            result = await supervisor.run(
                prompt=supervisor_prompt,
                deps=supervisor_deps,
                message_history=message_history,
                usage=usage,
                usage_limits=usage_limits,
                deferred_tool_results=deferred_tool_results
            )

            # Extract SupervisorOutput fields
            supervisor_output = result.output
            context["supervisor_history"] = agent_context
            if isinstance(supervisor_output, SupervisorOutput):
                confidence_score = supervisor_output.confidence_score
                context["task_achieved"] = supervisor_output.task_achieved
                context["detailed_summary"] = supervisor_output.detailed_summary
                context["proofs"] = supervisor_output.proofs
                context["last_output"] = supervisor_output.model_dump()
                context["supervisor_response"] = (
                    "Task achieved: "
                    f"{supervisor_output.task_achieved}\n"
                    f"Confidence: {supervisor_output.confidence_score:.2f}\n"
                    f"Detailed summary:\n{supervisor_output.detailed_summary}\n\n"
                    f"Proofs:\n{supervisor_output.proofs or 'None'}"
                )
            else:
                confidence_score = 0.5
                # Ensure detailed_summary is set even for non-SupervisorOutput results
                output_str = str(supervisor_output)
                context["last_output"] = output_str
                context["detailed_summary"] = output_str
                context["task_achieved"] = False
                context["proofs"] = ""
                context["supervisor_response"] = output_str

            validation_input = self._build_validation_input(
                confidence_score=confidence_score,
                result_context=context,
            )
            validation_context = self._build_validation_context(
                validation_input,
                max_tokens=12_000,
            )
            report_context = self._build_validation_context(
                validation_input,
                max_tokens=100_000,
            )
            validation_event = await self._run_validation_and_report(
                validation_input,
                validation_context,
                report_context,
            )
            if validation_event is not None:
                self._record_supervisor_result_for_validation_stop(
                    task=task_node.task,
                    validation_input=validation_input,
                )
                yield validation_event
                return

            yield ResultEvent(
                confidence_score=confidence_score,
                context=context,
            )
            return

        # ===== 异常处理 =====
        # token / usage 超限
        except UsageLimitExceeded as exc:
            yield emit(f"[SUPERVISOR] Usage limit reached: {exc}")
            yield ResultEvent(
                confidence_score=confidence_score or 0.5,
                context=context,
            )
            return

        # 正常协程取消（必须继续抛出）
        except (GeneratorExit, asyncio.CancelledError):
            # These exceptions must not be caught - re-raise to allow proper cleanup
            raise
        except Exception as exc:                            # 其他所有异常
            # Store error info in context before yielding
            # This prevents "generator didn't stop after throw()" if the generator
            # is being closed due to the exception
            context["last_output"] = f"detailed_summary=\"Agent error: {exc}. Agent: supervisor\""
            context["detailed_summary"] = f"Agent error: {exc}. Agent: supervisor"
            try:
                yield emit(f"[SUPERVISOR] Error: {exc}")
                yield ResultEvent(
                    confidence_score=confidence_score or 0.5,
                    context=context,
                )
            except GeneratorExit:
                # If generator is being closed, don't try to yield more
                pass
            return
