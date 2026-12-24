# Agent skills

Instructions for Claude Code. ComfyUI does not read them, and `.comfyignore` keeps them out of the published node pack.

| From | What | Licence |
| --- | --- | --- |
| [pstack](https://github.com/cursor/plugins/tree/main/pstack) by Lauren Tan | `poteto-mode`, its workflow skills, every `principle-*` skill and both agents | [MIT](licenses/pstack-LICENSE) |
| [Skills For Real Engineers](https://github.com/mattpocock/skills) by Matt Pocock | Planning (`wayfinder`, `grill-with-docs`, `to-spec`, `to-tickets`), building and debugging skills | [MIT](licenses/mattpocock-skills-LICENSE) |

The files are unchanged copies. [update-skills.sh](update-skills.sh) holds the exact commits and the list. Edit that script instead of the copies.

They are copied, not installed as plugins, because Claude Code cloud sessions do not add the plugin marketplaces that a repository lists.

Left out:

- Skills for TypeScript, bot pages, formal verification and catch-up videos, which do not fit this repository.
- Matt Pocock's `code-review`, because it would replace Claude Code's own `/code-review`.
- pstack's `tdd` and `teach`, because their names clash with Matt Pocock's. His `tdd` is here.
- pstack's `setup-pstack`, because it writes to the user's home folder and not to the repository.
