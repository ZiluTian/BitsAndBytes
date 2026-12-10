---
layout: page
title: About
permalink: /about/
---

**BitsAndBytes** is my collection of technical notes — source-level code traces,
field notes, and measured comparisons — mostly around ML compilers,
quantization pipelines, and inference systems.

Conventions the notes follow:

- **Traces over summaries.** Most posts follow one concrete artifact — a
  `conv2d` call, a tuner run, a tool call — through the real code path, with
  file-level references.
- **Version pins.** Claims are verified against specific repo commits or
  releases, noted in the post.
- **Measurements over vibes.** Where something is "faster", the post carries
  the numbers and how they were produced.

Links:

- Source for this site: [github.com/ZiluTian/BitsAndBytes](https://github.com/ZiluTian/BitsAndBytes)
- RSS/Atom feed: [/feed.xml]({{ '/feed.xml' | relative_url }})

Personal project; the notes and opinions here are my own.