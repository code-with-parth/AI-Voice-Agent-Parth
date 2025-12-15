import Link from 'next/link'
import { Github, Twitter, Linkedin, Mail } from 'lucide-react'

export function Footer() {
  return (
    <footer className="border-t bg-background">
      <div className="container py-12">
        <div className="grid grid-cols-1 gap-8 md:grid-cols-4">
          <div className="space-y-3">
            <Link href="/" className="flex items-center space-x-2">
              <span className="font-bold text-primary">ATSBoost</span>
            </Link>
            <p className="text-sm text-muted-foreground">
              AI-powered resume optimization to help you get past ATS systems and land your dream job.
            </p>
            <div className="flex space-x-4">
              <Link
                href="https://twitter.com"
                className="text-muted-foreground hover:text-foreground"
                aria-label="Twitter"
              >
                <Twitter className="h-5 w-5" />
              </Link>
              <Link
                href="https://linkedin.com"
                className="text-muted-foreground hover:text-foreground"
                aria-label="LinkedIn"
              >
                <Linkedin className="h-5 w-5" />
              </Link>
              <Link
                href="https://github.com"
                className="text-muted-foreground hover:text-foreground"
                aria-label="GitHub"
              >
                <Github className="h-5 w-5" />
              </Link>
              <Link
                href="mailto:contact@atsboost.com"
                className="text-muted-foreground hover:text-foreground"
                aria-label="Email"
              >
                <Mail className="h-5 w-5" />
              </Link>
            </div>
          </div>
          
          <div className="space-y-3">
            <h3 className="text-sm font-semibold">Product</h3>
            <div className="space-y-2">
              <Link
                href="/features"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Features
              </Link>
              <Link
                href="/pricing"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Pricing
              </Link>
              <Link
                href="/demo"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Demo
              </Link>
            </div>
          </div>
          
          <div className="space-y-3">
            <h3 className="text-sm font-semibold">Resources</h3>
            <div className="space-y-2">
              <Link
                href="/blog"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Blog
              </Link>
              <Link
                href="/guides"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Career Guides
              </Link>
              <Link
                href="/help"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Help Center
              </Link>
            </div>
          </div>
          
          <div className="space-y-3">
            <h3 className="text-sm font-semibold">Company</h3>
            <div className="space-y-2">
              <Link
                href="/about"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                About
              </Link>
              <Link
                href="/careers"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Careers
              </Link>
              <Link
                href="/contact"
                className="block text-sm text-muted-foreground hover:text-foreground"
              >
                Contact
              </Link>
            </div>
          </div>
        </div>
        
        <div className="mt-8 border-t pt-8">
          <div className="flex flex-col items-center justify-between md:flex-row">
            <p className="text-sm text-muted-foreground">
              © 2024 ATSBoost. All rights reserved.
            </p>
            <div className="mt-4 flex space-x-6 md:mt-0">
              <Link
                href="/privacy"
                className="text-sm text-muted-foreground hover:text-foreground"
              >
                Privacy Policy
              </Link>
              <Link
                href="/terms"
                className="text-sm text-muted-foreground hover:text-foreground"
              >
                Terms of Service
              </Link>
            </div>
          </div>
        </div>
      </div>
    </footer>
  )
}
