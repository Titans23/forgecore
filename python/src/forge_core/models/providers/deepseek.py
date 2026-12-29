"""DeepSeek dialect of Chat Completions. Keep private reasoning on its own route."""


def reasoning_content(message):
    state = message.get('provider_state', {})
    if state.get('provider') != 'deepseek':
        return ''
    return state.get('data', {}).get('reasoning_content', '')


def request_options(output_tokens, effort):
    options = {'max_tokens': output_tokens}
    if effort:
        options['extra_body'] = {'reasoning_effort': effort}
    return options
