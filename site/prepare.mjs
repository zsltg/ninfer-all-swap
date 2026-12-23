import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

// Keep the repository layout so relative links also work in GitHub's Markdown viewer.
function copy(source, destination) {
  const target = `.content/${destination}`
  mkdirSync(dirname(target), { recursive: true })
  copyFileSync(`../${source}`, target)
}

rmSync('.content', { recursive: true, force: true })
const files = execFileSync('git', [
  'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--',
  'README.md', 'CONTRIBUTING.md', 'CONTRIBUTORS.md', 'SECURITY.md',
  ...['bench', 'docs', 'eval', 'examples', 'kernel', 'scripts', 'tests', 'tools']
    .map(dir => `${dir}/*.md`),
  'docs/assets/*.svg'
], { cwd: '..', encoding: 'utf8' })

for (const file of files.split('\0')) {
  if (!file || !statSync(`../${file}`, { throwIfNoEntry: false })?.isFile()) continue
  copy(file, file.replace(/\bREADME\.md$/, 'index.md'))
}
// Keep one entry per date in Git. Give the web edition a navigable timeline.
const changelog = readFileSync('../CHANGELOG', 'utf8')
const dates = Array.from(changelog.matchAll(/^- \*\*(\d{4}-\d{2}-\d{2}):\*\* /gm), match => match[1])
if (!dates.length || dates.some((date, index) => index > 0 && date >= dates[index - 1])) {
  throw new Error('Keep one CHANGELOG entry per date in descending order.')
}
let month
const timeline = changelog.replace(/^- \*\*(\d{4}-\d{2})-(\d{2}):\*\* (.+)$/gm, (_, yearMonth, day, entry) => {
  const section = month === yearMonth ? '' : '\n## ' + yearMonth + '\n'
  month = yearMonth
  return section + '\n### ' + yearMonth + '-' + day + '\n\n' + entry + '\n'
})
writeFileSync('.content/changelog.md', timeline)
copy('docs/config-calculator.html', 'public/docs/config-calculator.html')
copy('site/logo.svg', 'public/logo.svg')
