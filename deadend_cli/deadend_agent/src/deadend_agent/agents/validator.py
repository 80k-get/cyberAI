# Copyright (C) 2025 Yassine Bargach
# Licensed under the GNU Affero General Public License v3
# See LICENSE file for full license information.

"""用于在不同 AI 代理之间进行工作流调度与路由的路由代理。
该模块实现了一个 AI 代理，用于分析当前安全研究工作流的状态，
并根据上下文、进展情况以及评估需求，决定下一步应调用哪个代理。
"""
from typing import Dict
from pydantic import BaseModel
from deadend_prompts import render_agent_instructions
from .factory import AgentRunner

class ValidatorOutput(BaseModel):
    reasoning: str
    exploit: str

class ValidatorAgent(AgentRunner):
    """
    路由代理用于将工作流重新定向到我们需要使用的特定代理。
    """
    def __init__(self, model, deps_type, tools, available_agents: Dict[str, str]):

        router_instructions = render_agent_instructions(
            "validator", 
            tools={},
            available_agents_length=len(available_agents),
            available_agents=available_agents
            )
        self._set_description()
        super().__init__(
            name="validator",
            model=model,
            instructions=router_instructions,
            deps_type=deps_type,
            output_type=ValidatorOutput,
            tools=[]
        )

    async def run(
        self,
        prompt,
        deps,
        message_history,
        usage,
        usage_limits,
        deferred_tool_results=None,
        *args,
        **kwargs
    ):
        return await super().run(
            prompt=prompt,
            deps=deps,
            message_history=message_history,
            usage=usage,
            usage_limits=usage_limits,
            deferred_tool_results=deferred_tool_results
        )

    def _set_description(self):
        self.description = "The validator agent role is validate the results found."
