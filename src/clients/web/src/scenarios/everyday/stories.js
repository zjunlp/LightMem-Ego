// The short captions are the context that accompanies the recorded clips.
export const stories = [
  {
    id: '04', tag: ['Smart glasses', '智能眼镜'], title: ['Where am I going?', '我现在要去哪里？'],
    body: ['A passenger asks for their destination after dark. The view through the window offers few clues. The glasses bring back a conversation from before the ride.',
      '天色已晚，车窗外的画面很难判断目的地。佩戴者向眼镜提问，系统从上车前的一段对话中找到了答案。'],
    note: ['At 16:07, before boarding, the passenger said they were going to Hanghai Inter-city Metro Station (杭海城际地铁站).',
      '16:07，乘客在上车前对同伴说，接下来要去杭海城际地铁站。'],
    prompt: ['Where did the passenger plan to go?', '乘客原计划去哪里？']
  },
  {
    id: '05', tag: ['Trip planning', '行程规划'], title: ['When the plan changes', '当出行计划临时改变'],
    body: ['A written itinerary joins memories captured on the go. Open a short entry, correct the plan and check the updated summary at a longer time scale.',
      '把出发前写好的行程导入记忆库。计划临时有变时，展开一条短时记录，更新内容，再到更长时间尺度查看摘要。'],
    note: ['The recording shows a text itinerary imported into Memory Studio and edited at the 30-second level. Original timestamps and frames are preserved.',
      '演示中，用户导入文本行程，在 30 秒层级编辑记录。原始时间戳和画面保持不变。'],
    prompt: ['What stays unchanged after the edit?', '修改后哪些信息保留不变？']
  },
  {
    id: '06', tag: ['Memory graph', '记忆图谱'], title: ['Follow the evidence', '沿着图谱回到现场'],
    body: ['How did two concepts become connected? Follow a link in the semantic graph, then open the corresponding episode to see the supporting moments.',
      '两个实体为什么会关联起来？在语义图中点开连线查看依据，再回到情节图，展开当时的事件和画面。'],
    note: ['The left graph opens episodes with audio and visual context. Links on the right reveal confidence and supporting facts.',
      '左侧情节图可展开事件的视听上下文，右侧语义图的连线展示置信度和支撑事实。'],
    prompt: ['Which graph shows the supporting facts?', '哪一张图能查看关系的支撑事实？']
  },
  {
    id: '07', tag: ['Research diary', '科研记录'], title: ['Rewind a lab observation', '回看实验中的颜色变化'],
    body: ['A single image only shows one moment. Replaying the first-person record brings the earlier colors back into view and puts the changes in order.',
      '只看眼前的画面，很难回忆颜色变化的先后顺序。第一视角记录把不同时间点的观察串联起来，方便复盘时逐一核对。'],
    note: ['This first-person recording revisits a laboratory observation. The wearer asks how the color changed over time.',
      '这段第一视角录像记录了实验室观察。佩戴者询问颜色随时间发生了怎样的变化。'],
    prompt: ['What is the wearer trying to recall?', '佩戴者想回忆什么？']
  }
]
