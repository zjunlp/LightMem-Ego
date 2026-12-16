export const NODE_COLOR_PALETTE = Object.freeze([
  { fill: '#8df9de', border: '#066e83', text: '#17263f', shadow: '#06b9a3' },
  { fill: '#93f7ff', border: '#0668a0', text: '#17263f', shadow: '#14b9d5' },
  { fill: '#a6e1ff', border: '#2957d1', text: '#17263f', shadow: '#3690f3' },
  { fill: '#d0c5ff', border: '#6035c3', text: '#17263f', shadow: '#9266f3' },
  { fill: '#bbcaff', border: '#3e35bd', text: '#17263f', shadow: '#6469ff' },
  { fill: '#f2c4ff', border: '#8f40cc', text: '#17263f', shadow: '#bc68f2' },
  { fill: '#ffe7af', border: '#ea6d40', text: '#17263f', shadow: '#ffad50' },
  { fill: '#a2ffe2', border: '#097c70', text: '#17263f', shadow: '#25c3a5' },
  { fill: '#b4d9ff', border: '#344dd0', text: '#17263f', shadow: '#639fff' },
  { fill: '#e5c5ff', border: '#7151da', text: '#17263f', shadow: '#ad86fe' },
  { fill: '#98edff', border: '#1762ba', text: '#17263f', shadow: '#21acc8' },
  { fill: '#b7f7fe', border: '#097fad', text: '#17263f', shadow: '#33c8d2' }
])

export const NODE_COLOR_STYLES = NODE_COLOR_PALETTE.map((color, index) => ({
  selector: `node[nodeColorIndex = "${index}"]`,
  style: {
    'background-color': color.fill,
    'border-color': color.border,
    color: color.text,
    'background-fill': 'linear-gradient',
    'background-gradient-direction': 'to-bottom-right',
    'background-gradient-stop-colors': color.fill + ' ' + color.shadow + ' ' + color.border,
    'underlay-color': color.shadow
  }
}))
