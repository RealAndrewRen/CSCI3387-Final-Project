# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Builds the video slide deck from slides_spec.json with PowerPoint (COM), and saves it as .pptx and .pdf.
# usage: powershell -ExecutionPolicy Bypass -File make_slides.ps1 SPEC.json OUT.pptx PROJECT_ROOT COLAB_URL
param([string]$SpecPath, [string]$Out, [string]$Root, [string]$ColabUrl)
$ErrorActionPreference = 'Stop'
$spec = Get-Content -Raw -Encoding UTF8 $SpecPath | ConvertFrom-Json
$C = @{}
foreach ($p in $spec.colors.PSObject.Properties) { $C[$p.Name] = $p.Value }
$IN = 72.0
$FACE = @{ head = 'Calibri'; body = 'Calibri'; mono = 'Courier New' }

function RGBof([string]$name) {
  $hex = $name
  if ($C.ContainsKey($name)) { $hex = $C[$name] }
  $r = [Convert]::ToInt32($hex.Substring(0, 2), 16)
  $g = [Convert]::ToInt32($hex.Substring(2, 2), 16)
  $b = [Convert]::ToInt32($hex.Substring(4, 2), 16)
  return [int]($r + 256 * $g + 65536 * $b)
}
function Opt($obj, [string]$name, $default) {
  if ($obj.PSObject.Properties.Name -contains $name -and $null -ne $obj.$name) { return $obj.$name }
  return $default
}

function Add-Text($slide, [double]$x, [double]$y, [double]$w, [double]$h, [string]$text, [double]$size,
                  [string]$color = 'ink', [string]$font = 'body', [bool]$bold = $false, [string]$align = 'l',
                  [string]$valign = 't') {
  $s = $slide.Shapes.AddTextbox(1, $x * $IN, $y * $IN, $w * $IN, $h * $IN)
  $tf = $s.TextFrame
  $tf.WordWrap = -1
  $tf.AutoSize = 0
  $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
  $tr = $tf.TextRange
  $tr.Text = $text.Replace("`r`n", "`r").Replace("`n", "`r")
  $tr.Font.Name = $FACE[$font]
  $tr.Font.Size = $size
  $tr.Font.Bold = $(if ($bold) { -1 } else { 0 })
  $tr.Font.Color.RGB = RGBof $color
  $tr.ParagraphFormat.Alignment = @{ l = 1; c = 2; r = 3 }[$align]
  $tf.VerticalAnchor = @{ t = 1; m = 3; b = 4 }[$valign]
  $s.Height = $h * $IN
  return $s
}

function Add-Box($slide, [double]$x, [double]$y, [double]$w, [double]$h, [string]$fill, [double]$radius = 0.05) {
  $s = $slide.Shapes.AddShape(5, $x * $IN, $y * $IN, $w * $IN, $h * $IN)
  $s.Fill.Solid()
  $s.Fill.ForeColor.RGB = RGBof $fill
  $s.Line.Visible = 0
  $s.Shadow.Visible = 0
  $s.Adjustments.Item(1) = $radius
  return $s
}

function Add-Stat($slide, $it) {
  $vs = [double](Opt $it 'vs' 40)
  Add-Box $slide $it.x $it.y $it.w $it.h 'tint' | Out-Null
  $pad = 0.25
  $vh = $vs / 72.0 * 1.25
  Add-Text $slide ($it.x + $pad) ($it.y + 0.2) ($it.w - 2 * $pad) $vh $it.value $vs (Opt $it 'vc' 'ink') 'body' $true | Out-Null
  Add-Text $slide ($it.x + $pad) ($it.y + 0.25 + $vh) ($it.w - 2 * $pad) ($it.h - $vh - 0.4) $it.label 15 'muted' | Out-Null
}

function Add-Rows($slide, $it) {
  $n = $it.items.Count
  $rowh = $it.h / $n
  $kw = [double](Opt $it 'kw' 0.6)
  $ch = [Math]::Min($rowh * 0.7, 0.62)
  $size = [double](Opt $it 's' 16)
  for ($i = 0; $i -lt $n; $i++) {
    $row = $it.items[$i]
    $y = $it.y + $i * $rowh
    $fill = $(if ((Opt $row 'hi' $false)) { 'accent' } else { 'dark' })
    Add-Box $slide $it.x ($y + ($rowh - $ch) / 2) $kw $ch $fill 0.2 | Out-Null
    Add-Text $slide $it.x ($y + ($rowh - $ch) / 2) $kw $ch $row.k ([Math]::Min($size, 16)) 'white' 'body' $true 'c' 'm' | Out-Null
    Add-Text $slide ($it.x + $kw + 0.2) $y ($it.w - $kw - 0.2) $rowh $row.text $size 'ink' 'body' $false 'l' 'm' | Out-Null
  }
}

function Add-Flow($slide, $it) {
  $n = $it.items.Count
  $gap = 0.55
  $bw = ($it.w - ($n - 1) * $gap) / $n
  for ($i = 0; $i -lt $n; $i++) {
    $x = $it.x + $i * ($bw + $gap)
    Add-Box $slide $x $it.y $bw $it.h 'tint' | Out-Null
    Add-Text $slide ($x + 0.25) $it.y ($bw - 0.5) $it.h $it.items[$i] 17 'ink' 'body' $false 'l' 'm' | Out-Null
    if ($i -lt $n - 1) {
      $a = $slide.Shapes.AddShape(33, ($x + $bw + 0.12) * $IN, ($it.y + $it.h / 2 - 0.17) * $IN, 0.31 * $IN, 0.34 * $IN)
      $a.Fill.Solid(); $a.Fill.ForeColor.RGB = RGBof 'muted'; $a.Line.Visible = 0
    }
  }
}

function Add-Bars($slide, $it) {
  $n = $it.items.Count
  $lw = [double](Opt $it 'lw' 3.3)
  $vw = 0.8
  $bx = $it.x + $lw + 0.15
  $bwmax = $it.w - $lw - 0.15 - $vw
  $rowh = $it.h / $n
  $bh = $rowh * 0.62
  $span = $it.max - $it.min
  $pct = (Opt $it 'fmt' '') -eq 'pct'
  $col = @{ base = 'base'; ours = 'ours'; best = 'accent'; ai = 'ai' }
  for ($i = 0; $i -lt $n; $i++) {
    $row = $it.items[$i]
    $y = $it.y + $i * $rowh
    $bold = $row.k -eq 'best'
    Add-Text $slide $it.x $y $lw $rowh $row.l 14 'ink' 'body' $bold 'r' 'm' | Out-Null
    $bw = [Math]::Max(0.04, ($row.v - $it.min) / $span * $bwmax)
    $b = $slide.Shapes.AddShape(1, $bx * $IN, ($y + ($rowh - $bh) / 2) * $IN, $bw * $IN, $bh * $IN)
    $b.Fill.Solid(); $b.Fill.ForeColor.RGB = RGBof $col[$row.k]; $b.Line.Visible = 0; $b.Shadow.Visible = 0
    $label = $(if ($pct) { '{0:0}%' -f ($row.v * 100) } else { '{0:0.000}' -f $row.v })
    Add-Text $slide ($bx + $bw + 0.08) $y $vw $rowh $label 14 'ink' 'body' $true 'l' 'm' | Out-Null
  }
  foreach ($ref in @(Opt $it 'refs' @())) {
    $rx = $bx + ($ref.v - $it.min) / $span * $bwmax
    $ln = $slide.Shapes.AddLine($rx * $IN, ($it.y - 0.05) * $IN, $rx * $IN, ($it.y + $it.h) * $IN)
    $ln.Line.ForeColor.RGB = RGBof 'muted'; $ln.Line.DashStyle = 4; $ln.Line.Weight = 1
    Add-Text $slide ($rx + 0.06) ($it.y - 0.32) 1.2 0.3 $ref.label 12 'muted' | Out-Null
  }
}

function Add-Compare($slide, $it) {
  $lw = $it.w * 0.46
  $cw = ($it.w - $lw) / 2
  $hh = 0.5
  Add-Text $slide ($it.x + $lw) $it.y $cw $hh $it.cols[0] 16 'muted' 'body' $true 'c' 'm' | Out-Null
  Add-Text $slide ($it.x + $lw + $cw) $it.y $cw $hh $it.cols[1] 16 'muted' 'body' $true 'c' 'm' | Out-Null
  $n = $it.rows.Count
  $rowh = ($it.h - $hh) / $n
  for ($i = 0; $i -lt $n; $i++) {
    $row = $it.rows[$i]
    $y = $it.y + $hh + $i * $rowh
    Add-Box $slide $it.x ($y + 0.08) $it.w ($rowh - 0.16) 'tint' | Out-Null
    Add-Text $slide ($it.x + 0.25) $y ($lw - 0.35) $rowh $row.l 16 'ink' 'body' $false 'l' 'm' | Out-Null
    Add-Text $slide ($it.x + $lw) $y $cw $rowh $row.a 32 'accent' 'body' $true 'c' 'm' | Out-Null
    Add-Text $slide ($it.x + $lw + $cw) $y $cw $rowh $row.b 32 'ours' 'body' $true 'c' 'm' | Out-Null
  }
}

function Add-Table($slide, $it) {
  # plain table with three rules (above and below the header, below the last row); row 1 is the header
  $rows = @($it.rows)
  $nr = $rows.Count
  $nc = @($rows[0]).Count
  $size = [double](Opt $it 's' 16)
  $rh = [double](Opt $it 'rh' 0.5)
  $sh = $slide.Shapes.AddTable($nr, $nc, $it.x * $IN, $it.y * $IN, $it.w * $IN, $nr * $rh * $IN)
  $tb = $sh.Table
  $tb.ApplyStyle('{2D5ABB26-0587-4C30-8999-92F81FD0307C}', $false)   # No Style, No Grid
  $cw = @($it.cw)
  for ($ci = 1; $ci -le $nc; $ci++) { $tb.Columns.Item($ci).Width = [double]$cw[$ci - 1] * $it.w * $IN }
  $align = [string](Opt $it 'al' ('l' + ('r' * ($nc - 1))))
  $boldRows = @(Opt $it 'bold' @())
  for ($r = 1; $r -le $nr; $r++) {
    $tb.Rows.Item($r).Height = $rh * $IN
    for ($ci = 1; $ci -le $nc; $ci++) {
      $tf = $tb.Cell($r, $ci).Shape.TextFrame
      $tf.MarginLeft = 5; $tf.MarginRight = 5; $tf.MarginTop = 3; $tf.MarginBottom = 3
      $tf.VerticalAnchor = 3
      $tr = $tf.TextRange
      $tr.Text = [string]@($rows[$r - 1])[$ci - 1]
      $tr.Font.Name = $FACE['body']
      $tr.Font.Size = $size
      $tr.Font.Color.RGB = RGBof $(if ($r -eq 1) { 'muted' } else { 'ink' })
      $tr.Font.Bold = $(if ($r -eq 1 -or $boldRows -contains $r) { -1 } else { 0 })
      $tr.ParagraphFormat.Alignment = @{ l = 1; c = 2; r = 3 }[[string]$align[$ci - 1]]
    }
  }
  for ($ci = 1; $ci -le $nc; $ci++) {
    foreach ($rule in @(@(1, 1, 1.25), @(1, 3, 0.75), @($nr, 3, 1.25))) {
      $b = $tb.Cell($rule[0], $ci).Borders.Item($rule[1])
      $b.Visible = -1; $b.Transparency = 0; $b.ForeColor.RGB = RGBof 'ink'; $b.Weight = $rule[2]
    }
  }
}

function Add-Image($slide, $it, [bool]$dark) {
  $path = Join-Path $Root ($it.path -replace '/', '\')
  $pic = $slide.Shapes.AddPicture($path, 0, -1, $it.x * $IN, $it.y * $IN)
  $pic.LockAspectRatio = -1
  $pic.Width = $it.w * $IN
  if ((Opt $it 'round' $false)) {
    $pic.AutoShapeType = 5
    $pic.Adjustments.Item(1) = 0.035
  }
  if ((Opt $it 'border' $false)) {
    $pic.Line.Visible = -1; $pic.Line.ForeColor.RGB = RGBof 'soft'; $pic.Line.Weight = 0.75
  }
}

$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Add(-1)   # with a window: without one, pictures and PDF export fail
$pres.PageSetup.SlideWidth = 960
$pres.PageSetup.SlideHeight = 540
$total = $spec.slides.Count
for ($k = 0; $k -lt $total; $k++) {
  $sd = $spec.slides[$k]
  $slide = $pres.Slides.Add($k + 1, 12)
  $dark = $sd.bg -eq 'dark'
  $slide.FollowMasterBackground = 0
  $slide.Background.Fill.Solid()
  $slide.Background.Fill.ForeColor.RGB = RGBof $(if ($dark) { 'dark' } else { 'white' })
  if ($sd.PSObject.Properties.Name -contains 'title') {
    Add-Text $slide 0.6 0.38 12.15 0.8 $sd.title 30 'ink' 'head' $true 'l' 'm' | Out-Null
  }
  foreach ($it in $sd.items) {
    switch ($it.t) {
      'text' {
        $s = Add-Text $slide $it.x $it.y $it.w $it.h ($it.text.Replace('{COLAB_URL}', $ColabUrl)) $it.s (Opt $it 'c' 'ink') (Opt $it 'f' 'body') (Opt $it 'b' $false) (Opt $it 'a' 'l') (Opt $it 'v' 't')
        if ((Opt $it 'frame' $false)) {
          $s.Line.Visible = -1; $s.Line.ForeColor.RGB = RGBof 'soft'; $s.Line.Weight = 0.75
          $s.TextFrame.MarginLeft = 12; $s.TextFrame.MarginRight = 12; $s.TextFrame.MarginTop = 10; $s.TextFrame.MarginBottom = 10
        }
      }
      'bullets' {
        $s = Add-Text $slide $it.x $it.y $it.w $it.h ($it.items -join "`r") $it.s (Opt $it 'c' 'ink')
        $tr = $s.TextFrame.TextRange
        $tr.ParagraphFormat.Bullet.Visible = -1
        $tr.ParagraphFormat.Bullet.Character = 8226
        $tr.ParagraphFormat.SpaceAfter = [double](Opt $it 'sa' 10)
        $s.TextFrame.Ruler.Levels.Item(1).FirstMargin = 0
        $s.TextFrame.Ruler.Levels.Item(1).LeftMargin = 18
      }
      'numbered' {
        $s = Add-Text $slide $it.x $it.y $it.w $it.h ($it.items -join "`r") $it.s (Opt $it 'c' 'ink')
        $pf = $s.TextFrame.TextRange.ParagraphFormat
        $pf.Bullet.Visible = -1
        $pf.Bullet.Type = 2     # numbered
        $pf.Bullet.Style = 3    # 1. 2. 3.
        $pf.SpaceAfter = [double](Opt $it 'sa' 10)
        $s.TextFrame.Ruler.Levels.Item(1).FirstMargin = 0
        $s.TextFrame.Ruler.Levels.Item(1).LeftMargin = 22
      }
      'table' { Add-Table $slide $it }
      'box' { Add-Box $slide $it.x $it.y $it.w $it.h $it.fill | Out-Null }
      'stat' { Add-Stat $slide $it }
      'rows' { Add-Rows $slide $it }
      'flow' { Add-Flow $slide $it }
      'bars' { Add-Bars $slide $it }
      'compare' { Add-Compare $slide $it }
      'img' { Add-Image $slide $it $dark }
    }
  }
  if ((Opt $sd 'num' $true)) {
    Add-Text $slide 11.75 7.0 1.0 0.3 ('{0}' -f ($k + 1)) 11 'muted' 'body' $false 'r' | Out-Null
  }
  $note = '[{0}, about {1} s] {2}' -f $sd.speaker, $sd.sec, $sd.notes
  $slide.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text = $note
}
try {
  $pres.SaveAs($Out, 24)
  $pres.SaveAs([IO.Path]::ChangeExtension($Out, '.pdf'), 32)
} finally {
  $pres.Close()
  if ($ppt.Presentations.Count -eq 0) { $ppt.Quit() }
}
Write-Output ('saved {0} slides to {1} (+ .pdf)' -f $total, $Out)
