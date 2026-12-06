import json, re, sys
src, out = sys.argv[1], sys.argv[2]
data = json.load(open(src))
t = " ".join(d["text"] for d in data)
t = re.sub(r"\[music\]", "", t)
t = re.sub(r"\s+", " ", t).strip()

H = [
 ("If I asked you to design", "##", "Introduction"),
 ("So to design something like this", "##", "Scope and Requirements"),
 ("So now that we know what Fuse needs to do", "##", "Basic Agent Architecture"),
 ("Okay, let's start with our first requirement", "##", "Requirement 1: Personalization"),
 ("And since we'll be deploying Fuse", "###", "Identity"),
 ("But the second part, which is memory", "###", "Memory"),
 ("For example, suppose you tell Fuse I prefer", "###", "Memory Writing and Updating"),
 ("Sometimes not everything important", "###", "Background Memory Consolidation (Dreaming)"),
 ("Now let's say we've implemented this simple memory system", "###", "Memory Retrieval"),
 ("But remembering your preferences isn't enough", "##", "Requirement 2: Connectivity"),
 ("Now first we need a way to connect Fuse", "###", "Connectors"),
 ("but just having a connection", "###", "Tools"),
 ("Now one common question that most people", "###", "Where Does MCP Fit?"),
 ("But there's also one more problem. Imagine", "###", "Skills"),
 ("So just to summarize, we've built quite a bit", "###", "Connectivity Summary"),
 ("So where were we?", "##", "Requirement 3: Persistent Execution"),
 ("Now, one simple option is for it to run", "###", "Execution Environment"),
 ("So this is where the idea of checkpointing", "###", "Checkpointing"),
 ("Now, saving progress is just one part", "###", "Task Queue, Workers and Idempotency"),
 ("But remember that one of the most magical", "##", "Requirement 4: Proactivity"),
 ("Now for the first one, there are three common ways", "###", "Triggers: When Does Fuse Wake Up?"),
 ("But waking up is only half the problem", "###", "Decision Engine"),
 ("But there's also one final piece here", "###", "Notification Controls"),
 ("Now Fuse can proactively identify things", "##", "Requirement 5: Multi-Channel Communication"),
 ("Now think of this as a single entry point", "###", "Communication Gateway"),
 ("Now here's another problem, right?", "###", "Linking Identities Across Channels"),
 ("Now remember that another problem here", "###", "Session Management"),
 ("However, there's a big difference between", "##", "Making It Production-Ready"),
 ("First, let's start with security", "###", "Security"),
 ("Now the second thing is reliability", "###", "Reliability and Evaluation"),
 ("Now, with all of these pieces in place", "##", "Putting It All Together: End-to-End Example"),
 ("So, that's pretty much it. This is how I would", "##", "Closing"),
]
# locate and insert from the end so offsets stay valid
pos = []
for a, lvl, title in H:
    i = t.find(a)
    assert i >= 0, a
    assert t.find(a, i+1) < 0, "dup " + a
    pos.append((i, lvl, title))
assert [p[0] for p in pos] == sorted(p[0] for p in pos)
pos.append((len(t), None, None))

def paras(s):
    sents = re.split(r"(?<=[.?!])\s+(?=[A-Z])", s.strip())
    return ["\n".join([]) or " ".join(sents[i:i+4]) for i in range(0, len(sents), 4)]

md = ["# Designing a Personal AI Agent (\"Fuse\"): AI System Design\n",
      "*Transcript of YouTube video `3CxWXjuEtt4`, stitched into readable text. Wording is verbatim from the auto-generated captions; only section headers and paragraph breaks were added.*\n"]
if pos[0][0] > 0:
    md += paras(t[:pos[0][0]])
for (i, lvl, title), (j, _, _) in zip(pos, pos[1:]):
    md.append(f"{lvl} {title}\n")
    md += [p + "\n" for p in paras(t[i:j])]
open(out, "w").write("\n".join(md))
