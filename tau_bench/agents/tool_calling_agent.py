# Copyright Sierra

import json
from litellm import completion
from typing import List, Optional, Dict, Any

from tau_bench.agents.base import Agent
from tau_bench.envs.base import Env
from tau_bench.types import SolveResult, Action, RESPOND_ACTION_NAME

from tau_bench.agents.llm_endpoint import agent_litellm_connection_kwargs # change_zxd

class ToolCallingAgent(Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str,
        provider: str,
        temperature: float = 0.0,
    ):
        self.tools_info = tools_info
        self.wiki = wiki
        self.model = model
        self.provider = provider
        self.temperature = temperature

    def solve(
        self, env: Env, task_index: Optional[int] = None, max_num_steps: int = 30
    ) -> SolveResult:
        total_cost = 0.0
        env_reset_res = env.reset(task_index=task_index)
        obs = env_reset_res.observation
        info = env_reset_res.info.model_dump()
        reward = 0.0
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.wiki},
            {"role": "user", "content": obs},
        ]
        # print('==================================')
        # print('self.model:::', self.model)
        # print('==================================')

        for _ in range(max_num_steps):
            res = completion(
                messages=messages,
                model=self.model,
                custom_llm_provider=self.provider,
                tools=self.tools_info,
                temperature=self.temperature,
                **agent_litellm_connection_kwargs(),  # change_zxd
            )
            next_message = res.choices[0].message.model_dump()
            # print('==================================')
            # print('next messages:::', next_message)
            # print('actions:::', )

            total_cost += res._hidden_params["response_cost"] or 0
            action = message_to_action(next_message)
            # print('==================================')

            env_response = env.step(action)
            reward = env_response.reward
            info = {**info, **env_response.info.model_dump()}
            if action.name != RESPOND_ACTION_NAME:
                # next_message["tool_calls"] = next_message["tool_calls"][:1]
                next_message['tool_calls'] = json.loads(re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", next_message['content'], flags=re.DOTALL).group(1))
                messages.extend(
                    [
                        next_message,
                        {
                            "role": "tool",
                            # "tool_call_id": next_message["tool_calls"][0]["id"],
                            # "name": next_message["tool_calls"][0]["function"]["name"],
                            "name": next_message["tool_calls"]["name"],
                            "content": env_response.observation,
                        },
                    ]
                )
            else:
                messages.extend(
                    [
                        next_message,
                        {"role": "user", "content": env_response.observation},
                    ]
                )
            if env_response.done:
                break
        return SolveResult(
            reward=reward,
            info=info,
            messages=messages,
            total_cost=total_cost,
        )

import re
def _debug_print(*parts: Any) -> None:
    print("[tau-bench-debug]", *parts)

def message_to_action(
    message: Dict[str, Any],
) -> Action:
    if "tool_calls" in message and message["tool_calls"] is not None and len(message["tool_calls"]) > 0 and message["tool_calls"][0]["function"] is not None:
        tool_call = message["tool_calls"][0]
        return Action(
            name=tool_call["function"]["name"],
            kwargs=json.loads(tool_call["function"]["arguments"]),
        )
    
    # Fallback for OpenAI-compatible servers that return tool calls as plain text
    # like: <tool_call>{"name":"foo","arguments":{...}}</tool_call>
    content = message.get("content")
    if isinstance(content, str):
        match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL)
        # print('==================================')
        # print('next messages:::', content)
        # print('match:::', match)
        # print('==================================\n\n\n')

        if match:
            try:
                tool_call_obj = json.loads(match.group(1))
                if (
                    isinstance(tool_call_obj, dict)
                    and isinstance(tool_call_obj.get("name"), str)
                    and isinstance(tool_call_obj.get("arguments"), dict)
                ):
                    # print('myself tool parse OKKKKKKKKKKKKK')
                    return Action(
                        name=tool_call_obj["name"],
                        kwargs=tool_call_obj["arguments"],
                    )
            except json.JSONDecodeError:
                # _debug_print("WARNING: failed to parse <tool_call> JSON", repr(content))
                pass
        else:
            print('直接回答:::', message["content"])
            return Action(name=RESPOND_ACTION_NAME, kwargs={"content": message["content"]})
    else:
        return Action(name=RESPOND_ACTION_NAME, kwargs={"content": message["content"]})
