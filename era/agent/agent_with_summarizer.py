import litellm
from minisweagent.exceptions import InterruptAgentFlow
from minisweagent.agents.default import DefaultAgent, AgentConfig

from jinja2 import StrictUndefined, Template

class DefaultAgentWithSummarizer(DefaultAgent):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.summarizer_kwargs = kwargs.get("summarizer", {})
        self.summarization_interval = self.summarizer_kwargs.get("interval", 5)
        self.summarizer_model_name = self.summarizer_kwargs.get("model_name", None)
        self.summarizer_model_kwargs = self.summarizer_kwargs.get("model_kwargs", {})
        self.summarizer_config = AgentConfig(**self.summarizer_kwargs)
        self.use_summarization = self.summarizer_model_name is not None
        self.last_summary = None
        self.summary_list = None
        self.trajectory = []
        self.all_messages = None
        self.task = None

    def run(self, task: str = "", **kwargs) -> dict:
        """Run step() until agent is finished. Returns dictionary with exit_status, submission keys."""
        self.task = task
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages = []
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        )

        while True:
            try:
                self.step()
                # print(f"--- Agent Call #{self.n_calls} Completed ---\n")
                if self.use_summarization and (self.n_calls % self.summarization_interval == 0):
                    # print("Summarizing", len(self.messages), "messages so far...")
                    self.messages, summarization_step = self.summarize_trajectory(self.messages, **self.summarizer_model_kwargs)
                    self.trajectory.append(summarization_step)

            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break

        # self.messages = self.all_messages if self.all_messages is not None else self.messages
        # if self.use_summarization:
        #     for msg in self.all_messages:
        #         print(msg)
        return self.messages[-1].get("extra", {})
    
    def get_trajectory(self):
        return self.trajectory
    
    def get_all_messages(self):
        return self.all_messages

    def summarize_trajectory(self, messages, **kwargs) -> str:

        def _render_template(template: str) -> str:
            return Template(template, undefined=StrictUndefined).render(**template_vars)

        def _parse_messages(messages):
            parsed_messages = []
            msg_string = ""
            for msg in messages:
                role = msg.get("role", "")
                if role == "assistant":
                    content = msg.get("content", "")
                    tool_calls = msg.get("tool_calls", [])
                    if tool_calls:
                        tool_arg = tool_calls[0]["function"]["arguments"]

                    msg_string += f"{content}\nTool: {tool_arg}"
                elif role == "tool":
                    raw_output = msg["extra"]["raw_output"]
                    if len(raw_output) > 5000:
                        raw_output = raw_output[:2500] + "\n...[truncated]..." + raw_output[-2500:]

                    msg_string += f"\nEnvironment:\n{raw_output}"
                    parsed_messages.append(msg_string)
                    msg_string = ""
            return parsed_messages

        if self.all_messages is None:
            self.all_messages = messages
        else:
            self.all_messages.extend(messages[2:])

        template_vars = {
            "previous_summary": self.summary_list,
            "task": self.task, 
            "events": _parse_messages(messages[2:]),  # Exclude initial system message
            }

        system_message = self.model.format_message(role="system", content=_render_template(self.summarizer_config.system_template))
        user_message = self.model.format_message(role="user", content=_render_template(self.summarizer_config.instance_template))

        summary_response = litellm.completion(
            model=self.summarizer_model_name,
            messages=[system_message, user_message],
            **kwargs,
        )

        prompt_token_ids = summary_response.prompt_token_ids
        summary_token_ids = summary_response.choices[0]["provider_specific_fields"]["token_ids"]
        self.last_summary = summary_response.choices[0].message.content
        if self.summary_list is None:
            self.summary_list = [self.last_summary]
        else:
            self.summary_list.append(self.last_summary)

        self.messages = []
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
            self.model.format_message(role="user", content=self.last_summary),
        )

        # print("After summarization, total messages:", len(self.messages))

        return self.messages, (prompt_token_ids, summary_token_ids)